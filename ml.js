import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgl';
import '@tensorflow/tfjs-backend-wasm';
import * as handPoseDetection from '@tensorflow-models/hand-pose-detection';

export class HandGestureApp {
  constructor(videoElement, canvasCtx, canvasWrapper) {
    this.video = videoElement;
    this.ctx = canvasCtx;
    this.canvas = canvasWrapper;

    this.detector = null;
    this.cnnModel = null;
    
    this.isPredicting = false;
    this.lastRecognizedWord = "";
    this.lastWordTime = Date.now();
    this.wordsHistory = [];
    
    // UI elements
    this.subtitleEl = document.querySelector('.subtitle-text');
    this.historyEl = document.getElementById('history-list');
    this.statusDot = document.getElementById('cnn-status-dot');
    this.statusText = document.getElementById('cnn-status-text');
  }

  async initialize() {
    this.updateStatus('Initializing Machine Learning pipelines...', 'loading');
    
    // 1. Optimize TFJS Backend for different PC configurations
    try {
      await tf.setBackend('webgl');
      console.log('Using WebGL backend for GPU acceleration.');
    } catch (e) {
      console.warn('WebGL failed, falling back to WASM or CPU.', e);
      await tf.setBackend('wasm');
    }
    await tf.ready();

    // 2. Load the Hand Pose Detector Model
    this.updateStatus('Loading hand tracking model...', 'loading');
    try {
      const model = handPoseDetection.SupportedModels.MediaPipeHands;
      const detectorConfig = {
        runtime: 'tfjs', // Using tfjs instead of actual mediapipe runtime for better compatibility if offline
        modelType: 'full',
        maxHands: 2,
      };
      this.detector = await handPoseDetection.createDetector(model, detectorConfig);
    } catch(err) {
      console.error('Error loading detector:', err);
      this.updateStatus('Error loading detector. Check console.', 'loading');
      return false;
    }

    // 3. Load user's Custom CNN Model
    this.updateStatus('Loading CNN model...', 'loading');
    try {
      // NOTE: Replace './model/model.json' with actual trained CNN path here.
      // We wrap in try-catch to simulate fallback if the user hasn't supplied it yet.
      // this.cnnModel = await tf.loadLayersModel('./model/model.json');
      
      // MOCK: Generate a mock CNN for immediate demo purposes.
      this.cnnModel = this.buildMockCNN();
      console.log('CNN Model initialized (mock loaded default).');
      
    } catch(err) {
      console.warn("Could not load user's CNN. Supplying fallback Mock CNN.", err);
      this.cnnModel = this.buildMockCNN();
    }

    this.updateStatus('System Ready. Waiting for camera...', 'ready');
    return true;
  }
  
  // Creates a blank sequential model to demonstrate 2D CNN usage
  buildMockCNN() {
    const model = tf.sequential();
    model.add(tf.layers.conv2d({ filters: 32, kernelSize: 3, activation: 'relu', inputShape: [28, 28, 1] }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 26, activation: 'softmax' })); // 26 letters (A-Z)
    // Not compiled because it's just for mock prediction until user model is loaded.
    return model;
  }

  updateStatus(message, state) {
    this.statusText.textContent = message;
    this.statusDot.className = `dot ${state}`;
  }

  async startPredictionLoop() {
    if(!this.detector) return;
    this.isPredicting = true;
    this.predictFrame();
  }

  stopPredictionLoop() {
    this.isPredicting = false;
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.subtitleEl.textContent = "Processing...";
  }

  async predictFrame() {
    if (!this.isPredicting) return;

    if (this.video.readyState >= 2) {
      try {
        const hands = await this.detector.estimateHands(this.video);
        
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

        if (hands.length > 0) {
          const hand = hands[0];
          this.drawHand(hand.keypoints);
          
          // Extract Hand Bounding Box to crop image for the 2D CNN
          const kps = hand.keypoints;
          let xMin = this.video.videoWidth, yMin = this.video.videoHeight;
          let xMax = 0, yMax = 0;
          
          for(let kp of kps) {
            if(kp.x < xMin) xMin = kp.x;
            if(kp.y < yMin) yMin = kp.y;
            if(kp.x > xMax) xMax = kp.x;
            if(kp.y > yMax) yMax = kp.y;
          }
          
          // Add padding for the CNN bounds
          const padding = 20;
          xMin = Math.max(0, xMin - padding);
          yMin = Math.max(0, yMin - padding);
          xMax = Math.min(this.video.videoWidth, xMax + padding);
          yMax = Math.min(this.video.videoHeight, yMax + padding);
          
          const width = xMax - xMin;
          const height = yMax - yMin;

          if (width > 0 && height > 0) {
              const bbox = { xMin, yMin, width, height };
              // Execute CNN prediction using the raw image slice
              const predictionStr = await this.runCNN(bbox, this.video);
              this.handleDetectedWord(predictionStr);
          } else {
              this.subtitleEl.textContent = "Adjust hand position";
          }
        } else {
          this.subtitleEl.textContent = "No hand detected";
          this.subtitleEl.style.color = 'var(--text-secondary)';
        }
      } catch (err) {
         console.error("Prediction loop issue: ", err);
      }
    }

    // Schedule next frame optimized for browser screen refresh
    requestAnimationFrame(() => this.predictFrame());
  }
  
  async runCNN(bbox, videoElement) {
    return tf.tidy(() => {
        // Convert the video element to a tensor
        let imgTensor = tf.browser.fromPixels(videoElement);
        
        // Slice the tensor to our hand bounding box
        imgTensor = imgTensor.slice([Math.floor(bbox.yMin), Math.floor(bbox.xMin), 0], 
                                  [Math.floor(bbox.height), Math.floor(bbox.width), 3]);
        
        // Resize to 28x28 required by our Sign Language MNIST model
        let resized = tf.image.resizeBilinear(imgTensor, [28, 28]);
        
        // Convert to Grayscale (Average across RGB channels)
        let gray = resized.mean(2).expandDims(2); 

        // Normalize 0-255 to 0-1 and add batch dimension
        let normalized = gray.div(255.0).expandDims(0);
        
        // Run inference
        const prediction = this.cnnModel.predict(normalized);
        const classIdx = prediction.argMax(-1).dataSync()[0];
        
        // Map 0-25 to A-Z
        const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        return `Sign: ${letters[classIdx]}`;
    });
  }

  handleDetectedWord(word) {
    this.subtitleEl.textContent = word;
    this.subtitleEl.style.color = '#fff';

    const now = Date.now();
    // Only accept new word if it's different and some time has passed to prevent rapid spam
    if (word !== this.lastRecognizedWord || now - this.lastWordTime > 3000) {
      this.lastRecognizedWord = word;
      this.lastWordTime = now;
      this.addWordToHistory(word);
    }
  }

  addWordToHistory(word) {
    if(!word || word === "Unknown") return;
    
    const li = document.createElement('div');
    li.className = 'history-item';
    li.textContent = word;
    this.historyEl.appendChild(li);
    
    // Auto scroll
    this.historyEl.scrollTop = this.historyEl.scrollHeight;
    
    // Limit to keep UI clean, keep the last 15 items
    if (this.historyEl.children.length > 15) {
      this.historyEl.removeChild(this.historyEl.children[0]);
    }
  }

  drawHand(keypoints) {
    for (let point of keypoints) {
      this.ctx.beginPath();
      this.ctx.arc(point.x, point.y, 5, 0, 2 * Math.PI);
      this.ctx.fillStyle = "rgba(99, 102, 241, 0.8)"; // Accent Color
      this.ctx.fill();
    }
  }
}
