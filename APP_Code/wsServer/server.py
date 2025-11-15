from tornado.ioloop import PeriodicCallback
import tornado.websocket
import tornado.web
import threading
import time
import inference
import queue
import torch

# Emotion name to VA values mapping (matches inputForModel.json)
EMOTION_MAP = {
    "bored": [[-0.65, -0.45], [-0.64, -0.46], [-0.62, -0.5], [-0.62, -0.51], [-0.61, -0.52], [-0.6, 0.52], [-0.59, -0.52], [-0.58, -0.53], [-0.58, -0.54], [-0.56, -0.53], [-0.56, -0.52], [-0.55, -0.54], [-0.55, -0.56], [-0.54, -0.58], [-0.51, -0.58], [-0.5, -0.6]],
    "sad": [[-0.35, -0.7], [-0.34, -0.71], [-0.33, -0.72], [-0.34, -0.73], [-0.32, -0.74], [-0.31, -0.75], [-0.31, -0.76], [-0.3, -0.77], [-0.29, -0.79], [-0.27, -0.79], [-0.26, -0.8], [-0.26, -0.81], [-0.24, -0.81], [-0.23, -0.82], [-0.22, -0.84], [-0.2, -0.85]],
    "worry": [[0.21, -0.85], [0.22, -0.82], [0.22, -0.81], [0.24, -0.8], [0.25, -0.79], [0.25, -0.78], [0.26, -0.78], [0.28, -0.77], [0.29, -0.75], [0.29, -0.74], [0.3, -0.74], [0.3, -0.75], [0.31, -0.73], [0.33, -0.72], [0.34, -0.71], [0.35, -0.7]],
    "angry": [[0.45, -0.6], [0.46, -0.6], [0.47, -0.59], [0.48, -0.57], [0.49, -0.58], [0.49, -0.56], [0.5, -0.55], [0.51, -0.54], [0.52, -0.53], [0.52, -0.51], [0.53, -0.5], [0.53, -0.49], [0.55, -0.47], [0.58, -0.46], [0.59, -0.45], [0.6, -0.45]],
    "tense": [[0.65, -0.25], [0.67, -0.21], [0.68, -0.18], [0.69, -0.18], [0.7, -0.16], [0.71, -0.16], [0.73, -0.15], [0.75, -0.14], [0.77, -0.13], [0.77, -0.13], [0.79, -0.12], [0.78, -0.12], [0.78, -0.1], [0.79, -0.1], [0.81, -0.11], [0.8, -0.1]],
    "surprise": [[0.8, 0.1], [0.78, 0.11], [0.78, 0.12], [0.77, 0.13], [0.77, 0.16], [0.75, 0.18], [0.75, 0.15], [0.74, 0.19], [0.72, 0.19], [0.71, 0.21], [0.69, 0.19], [0.67, 0.2], [0.67, 0.23], [0.66, 0.21], [0.65, 0.22], [0.65, 0.25]],
    "gloomy": [[-0.3, -0.4], [-0.27, -0.36], [-0.25, -0.34], [-0.22, -0.31], [-0.21, -0.3], [-0.2, -0.29], [-0.2, -0.25], [-0.19, -0.23], [-0.18, -0.23], [-0.16, -0.21], [-0.15, -0.2], [-0.13, -0.2], [-0.13, -0.19], [-0.11, -0.18], [-0.1, -0.17], [-0.1, -0.15]],
    "serene": [[-0.15, -0.15], [-0.1, -0.15], [-0.09, -0.13], [-0.08, -0.11], [-0.07, -0.09], [-0.07, -0.07], [-0.06, -0.05], [-0.05, -0.05], [-0.04, -0.03], [-0.03, -0.02], [0, 0], [0.01, -0.01], [0.04, 0.04], [0.05, 0.05], [0.05, 0.05], [0.05, 0.05]],
    "pleased": [[0.2, 0.25], [0.23, 0.27], [0.25, 0.27], [0.25, 0.28], [0.26, 0.28], [0.26, 0.34], [0.26, 0.31], [0.27, 0.32], [0.28, 0.33], [0.29, 0.34], [0.3, 0.35], [0.33, 0.36], [0.34, 0.37], [0.37, 0.4], [0.4, 0.42], [0.5, 0.45]],
    "elated": [[0.2, 0.25], [0.2, 0.27], [0.21, 0.29], [0.24, 0.28], [0.27, 0.3], [0.29, 0.33], [0.29, 0.35], [0.3, 0.35], [0.3, 0.34], [0.31, 0.35], [0.32, 0.36], [0.32, 0.38], [0.32, 0.37], [0.4, 0.41], [0.43, 0.42], [0.45, 0.45]],
    "excited": [[0.45, 0.55], [0.47, 0.52], [0.47, 0.52], [0.49, 0.5], [0.49, 0.49], [0.48, 0.48], [0.5, 0.46], [0.51, 0.45], [0.52, 0.45], [0.53, 0.44], [0.55, 0.43], [0.54, 0.43], [0.55, 0.42], [0.57, 0.42], [0.58, 0.41], [0.6, 0.4]],
    "happy": [[0.25, 0.65], [0.23, 0.67], [0.23, 0.7], [0.22, 0.72], [0.21, 0.71], [0.21, 0.73], [0.2, 0.73], [0.19, 0.74], [0.16, 0.74], [0.16, 0.75], [0.14, 0.76], [0.14, 0.77], [0.13, 0.77], [0.12, 0.78], [0.12, 0.79], [0.1, 0.8]],
    "contented": [[-0.2, 0.8], [-0.21, 0.77], [-0.23, 0.76], [-0.24, 0.75], [-0.24, 0.74], [-0.25, 0.74], [-0.25, 0.73], [-0.27, 0.74], [-0.27, 0.72], [-0.28, 0.69], [-0.29, 0.69], [-0.29, 0.68], [-0.31, 0.67], [-0.32, 0.67], [-0.33, 0.66], [-0.35, 0.65]],
    "relaxed": [[-0.45, 0.55], [-0.49, 0.52], [-0.51, 0.49], [-0.52, 0.49], [-0.52, 0.48], [-0.52, 0.47], [-0.54, 0.46], [-0.54, 0.48], [-0.55, 0.46], [-0.55, 0.47], [-0.56, 0.45], [-0.56, 0.45], [-0.57, 0.45], [-0.58, 0.43], [-0.59, 0.42], [-0.6, 0.4]],
    "calm": [[-0.7, 0.25], [-0.72, 0.22], [-0.73, 0.21], [-0.74, 0.19], [-0.75, 0.18], [-0.75, 0.17], [-0.75, 0.16], [-0.76, 0.16], [-0.76, 0.15], [-0.77, 0.15], [-0.77, 0.13], [-0.78, 0.14], [-0.8, 0.12], [-0.81, 0.11], [-0.83, 0.13], [-0.85, 0.1]],
    "sleepy": [[-0.85, 0.25], [-0.84, 0.22], [-0.82, 0.23], [-0.81, 0.21], [-0.78, 0.2], [-0.77, 0.19], [-0.77, 0.19], [-0.76, 0.17], [-0.76, 0.18], [-0.75, 0.16], [-0.74, 0.15], [-0.73, 0.14], [-0.72, 0.14], [-0.71, 0.13], [-0.71, 0.13], [-0.7, 0.1]]
}

running = False
# Use a queue to store results with WebSocket handler reference
result_queue = queue.Queue()

emo = None
musicPath = "test_data.txt"
pre_out = None

# Check GPU availability and print status
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if torch.cuda.is_available():
    print(f"✓ GPU Detected: {torch.cuda.get_device_name(0)}")
    print(f"✓ CUDA Version: {torch.version.cuda}")
    print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print("✓ Using GPU for inference")
else:
    print("⚠ WARNING: No GPU detected! Using CPU (will be very slow)")
    print("  For real-time performance, you need a GPU with CUDA support")
    print(f"  Current device: {device}")


def processThread():
    global emo
    global pre_out
    global result_queue
    print("processThread start")
    while True:
        if emo != None:
            localEmo = emo
            emo = None
            print(f"Processing emotion data: {len(localEmo)} values")
            start_time = time.time()
            # localEmo is already a list of 16 tuples, pass it directly
            res, pre_out = inference.inference(
                inference.median, localEmo, musicPath, pre_out)
            content = inference.buildPlaySeq(res)
            elapsed = time.time() - start_time
            print(f"Generated play sequence in {elapsed:.2f}s, length: {len(content) if content else 0}")
            # Put result in queue to be picked up by WebSocket handler
            result_queue.put(content)
        time.sleep(0.05)  # Reduced sleep time for faster response


class WebSocket(tornado.websocket.WebSocketHandler):
    def __init__(self, application, request, **kwargs):
        global running
        if running:
            self.close()
        running = True
        self.looper = None
        print("running", running)
        super().__init__(application, request, **kwargs)
        # Start checking for results immediately
        self.check_results()

    def on_message(self, message):
        global emo
        global pre_out
        if self.looper == None:
            pre_out = None
            # Reduced polling interval from 10ms to 50ms since we also check on result queue
            self.looper = PeriodicCallback(self.check_results, 50)
            self.looper.start()

        try:
            dataPair = message.split(":")
            print(f"Received message: {message}, split: {dataPair}")
            
            # Handle "emotion:name" format
            if len(dataPair) >= 2 and dataPair[0] == "emotion":
                emotion_name = dataPair[1].strip()
                if emotion_name in EMOTION_MAP:
                    # Get emotion data (already in correct format: list of 16 [valence, arousal] pairs)
                    emo = EMOTION_MAP[emotion_name]
                    print(f"Processed emotion '{emotion_name}' with {len(emo)} VA values")
                else:
                    print(f"Unknown emotion: {emotion_name}")
            # Handle legacy "emo:value1,value2" format
            elif len(dataPair) >= 2 and dataPair[0] == "emo":
                estr = dataPair[1].split(",")
                if len(estr) >= 2:
                    emo = [[float(estr[0]), float(estr[1])] for _ in range(16)]
                    print(f"Processed legacy emo format: {emo[0]}")
        except Exception as err:
            print(f"Error processing message: {err}")
            import traceback
            traceback.print_exc()

    def check_origin(self, origin):
        return True

    def on_close(self):
        global running
        running = False
        if self.looper:
            self.looper.stop()
        print("running", running)

    def check_results(self):
        """Check for results in the queue and send immediately"""
        global result_queue
        try:
            # Non-blocking check for results
            while True:
                try:
                    content = result_queue.get_nowait()
                    if content:
                        self.write_message(content)
                        print(f"Sent music sequence to client, length: {len(content)}")
                except queue.Empty:
                    break
        except tornado.websocket.WebSocketClosedError:
            if self.looper:
                self.looper.stop()
        except Exception as err:
            print(f"Error in check_results: {err}")


threading.Thread(target=processThread, daemon=True).start()
handlers = [(r"/websocket", WebSocket)]
application = tornado.web.Application(handlers)
application.listen(8208)
tornado.ioloop.IOLoop.instance().start()
