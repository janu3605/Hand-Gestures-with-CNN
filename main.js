import { HandGestureApp } from './ml.js';

document.addEventListener('DOMContentLoaded', () => {
  const videoFeed = document.getElementById('webcam-feed');
  const btnToggleCam = document.getElementById('btn-toggle-cam');
  const overlayCanvas = document.getElementById('gesture-canvas');
  
  const ctx = overlayCanvas.getContext('2d');
  
  let stream = null;
  let isVideoPlaying = false;

  // Initialize the ML App
  const app = new HandGestureApp(videoFeed, ctx, overlayCanvas);
  
  // Resize overlay canvas to match video element size
  const resizeCanvas = () => {
    overlayCanvas.width = videoFeed.clientWidth;
    overlayCanvas.height = videoFeed.clientHeight;
  };
  window.addEventListener('resize', resizeCanvas);
  videoFeed.addEventListener('loadedmetadata', resizeCanvas);

  btnToggleCam.addEventListener('click', async () => {
    if (!stream) {
      try {
        // Optimal config for various PCs (lower resolution is faster for ML, but HD is better for reading)
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
          audio: false
        });
        videoFeed.srcObject = stream;
        btnToggleCam.textContent = 'Stop Camera';
        btnToggleCam.style.background = '#ef4444'; // Red tint
        
        // When video is ready, start the ML Loop
        videoFeed.onloadeddata = async () => {
          isVideoPlaying = true;
          await app.startPredictionLoop();
        };

      } catch (err) {
        console.error("Camera access denied or unavailabile: ", err);
        alert("Please allow camera access and ensure your webcam is connected.");
      }
    } else {
      // Stop the stream
      stream.getTracks().forEach(track => track.stop());
      stream = null;
      videoFeed.srcObject = null;
      btnToggleCam.textContent = 'Start Camera';
      btnToggleCam.style.background = 'var(--accent-color)';
      isVideoPlaying = false;
      app.stopPredictionLoop();
    }
  });

  // Call initialization logic in ml.js
  app.initialize().then(() => {
    // Automatically trigger camera click for demo once loaded
    // btnToggleCam.click();
  });
});
