import React, { useRef, useEffect, useState, useCallback } from 'react';
import { FilesetResolver, ObjectDetector } from '@mediapipe/tasks-vision';
import './index.css';

const AVAILABLE_MODELS = [
  "mlx-community/gemma-4-E2B-it-4bit",
  "mlx-community/gemma-4-E4B-it-4bit",
  "mlx-community/gemma-4-26B-A4B-it-4bit",
  "mlx-community/gemma-4-31B-it-4bit"
];

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const requestRef = useRef(null);
  const detectorRef = useRef(null);
  const autoPilotTimerRef = useRef(null);
  
  const [stream, setStream] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [resultText, setResultText] = useState("System ready. Standby for visual input.");
  const [gemmaBoxes, setGemmaBoxes] = useState([]);
  const [mediaPipeBoxes, setMediaPipeBoxes] = useState([]);
  const [selectedModel, setSelectedModel] = useState(AVAILABLE_MODELS[0]);
  const [isModelLoading, setIsModelLoading] = useState(false);
  const [isAutoPilot, setIsAutoPilot] = useState(false);
  
  // Use a ref for processing state so setInterval gets the latest value without rebinding
  const isProcessingRef = useRef(false);
  isProcessingRef.current = isProcessing;

  useEffect(() => {
    let active = true;
    async function setupVision() {
      try {
        const mediaStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1080 } },
          audio: false
        });
        if (!active) return;
        setStream(mediaStream);
        if (videoRef.current) {
          videoRef.current.srcObject = mediaStream;
        }

        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9/wasm"
        );
        const detector = await ObjectDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
            delegate: "GPU"
          },
          scoreThreshold: 0.5,
          runningMode: "VIDEO"
        });
        detectorRef.current = detector;
        
        const renderLoop = () => {
          if (videoRef.current && detectorRef.current && videoRef.current.readyState >= 2) {
            const detections = detectorRef.current.detectForVideo(videoRef.current, performance.now());
            const videoWidth = videoRef.current.videoWidth;
            const videoHeight = videoRef.current.videoHeight;
            
            const newBoxes = detections.detections.map(d => {
               return {
                 top: (d.boundingBox.originY / videoHeight) * 100,
                 left: (d.boundingBox.originX / videoWidth) * 100,
                 width: (d.boundingBox.width / videoWidth) * 100,
                 height: (d.boundingBox.height / videoHeight) * 100,
                 label: d.categories[0].categoryName + " " + Math.round(d.categories[0].score * 100) + "%"
               };
            });
            setMediaPipeBoxes(newBoxes);
          }
          requestRef.current = requestAnimationFrame(renderLoop);
        };
        requestRef.current = requestAnimationFrame(renderLoop);

      } catch (err) {
        console.error("Setup Error:", err);
        setResultText("Error initializing vision system.");
      }
    }
    setupVision();
    
    return () => {
      active = false;
      if (stream) stream.getTracks().forEach(track => track.stop());
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    };
  }, []);

  const handleModelChange = async (e) => {
    const newModel = e.target.value;
    setSelectedModel(newModel);
    setResultText(`[SYSTEM] Initializing weight transfer for ${newModel}...`);
    setIsModelLoading(true);
    
    try {
      const res = await fetch("http://localhost:8001/api/set_model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: newModel })
      });
      if (res.ok) {
        setResultText(`[SYSTEM] Model bound to Apple Silicon memory. Ready.`);
      } else {
        const error = await res.json();
        setResultText(`[ERROR] ${error.detail}`);
      }
    } catch (err) {
      setResultText(`[ERROR] Engine offline.`);
    } finally {
      setIsModelLoading(false);
    }
  };

  const captureFrame = () => {
    if (!videoRef.current || !canvasRef.current) return null;
    const video = videoRef.current;
    if (video.videoWidth === 0) return null;
    const canvas = canvasRef.current;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.6); // Compress for network speed
  };

  const runInference = async (prompt, maxTokens = 150, isDetection = false, isSilent = false) => {
    if (isProcessingRef.current || isModelLoading) return;
    
    const base64Image = captureFrame();
    if (!base64Image) return;

    setIsProcessing(true);
    if (!isSilent) setResultText(`[PROCESSING] Transmitting frame to ${selectedModel.split('/').pop()} via MLX...`);
    if (isDetection) setGemmaBoxes([]);

    try {
      const res = await fetch("http://localhost:8001/api/inference", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: base64Image,
          prompt: prompt,
          max_tokens: maxTokens
        })
      });

      if (!res.ok) throw new Error("Inference execution failed");

      const data = await res.json();
      const responseText = data.response;
      
      if (isDetection) {
        try {
          const jsonMatch = responseText.match(/\[\s*\{.*\}\s*\]/s);
          if (jsonMatch) {
            const boxes = JSON.parse(jsonMatch[0]);
            const parsedBoxes = boxes.map(b => {
              const [y1, x1, y2, x2] = b.box_2d;
              return {
                top: (y1 / 1000) * 100,
                left: (x1 / 1000) * 100,
                width: ((x2 - x1) / 1000) * 100,
                height: ((y2 - y1) / 1000) * 100,
                label: b.label
              };
            });
            setGemmaBoxes(parsedBoxes);
            setResultText(`[RESULT] Detected ${parsedBoxes.length} objective(s).\n\n${responseText}`);
          } else {
             setResultText(`[ANALYSIS FAILED] No JSON structure located.\n${responseText}`);
          }
        } catch (e) {
             setResultText(`[PARSE ERROR] Invalid coordinate format.\n${responseText}`);
        }
      } else {
        setResultText(`[AUTO-PILOT ACTIVE] -> ${responseText}`);
      }
      
    } catch (err) {
      if (!isSilent) setResultText(`[ERROR] ${err.message}`);
    } finally {
      setIsProcessing(false);
    }
  };

  useEffect(() => {
    if (isAutoPilot) {
      // Clear Gemma GUI boxes so we only see real-time MP boxes
      setGemmaBoxes([]);
      setResultText("[AUTO-PILOT] Observing scene... sending telemetry every 6s.");
      autoPilotTimerRef.current = setInterval(() => {
        runInference("Briefly describe what is currently happening in the scene in one sentence.", 50, false, true);
      }, 6000);
    } else {
      if (autoPilotTimerRef.current) clearInterval(autoPilotTimerRef.current);
      setResultText("[SYSTEM] Auto-Pilot disengaged. Standing by.");
    }
    return () => {
      if (autoPilotTimerRef.current) clearInterval(autoPilotTimerRef.current);
    };
  }, [isAutoPilot]); 

  const toggleAutoPilot = () => {
    setIsAutoPilot(!isAutoPilot);
  };

  const actions = [
    {
      id: "caption",
      icon: "👁️",
      label: "Analyze Scene",
      onClick: () => runInference("Write a short, detailed description of this entire image. Focus on objects, lighting, and ambiance.", 150)
    },
    {
      id: "detect",
      icon: "🎯",
      label: "Target Objects",
      onClick: () => runInference('Identify the prominent objects in this image. Return their bounding boxes in strict JSON format: [{"box_2d": [ymin, xmin, ymax, xmax], "label": "object"}] on a 1000x1000 scale.', 250, true)
    },
    {
      id: "gui",
      icon: "📱",
      label: "Extract UI",
      onClick: () => runInference('Identify GUI components like buttons, images, icons. Return their bounding boxes in strict JSON format: [{"box_2d": [ymin, xmin, ymax, xmax], "label": "button"}] on a 1000x1000 scale.', 300, true)
    }
  ];

  return (
    <>
      <div className={`camera-backdrop ${isProcessing && !isAutoPilot ? 'is-processing' : ''}`}>
        <video ref={videoRef} className="camera-feed" autoPlay playsInline muted></video>
        <div className="scanning-overlay"></div>
        <canvas ref={canvasRef} style={{ display: 'none' }}></canvas>
        
        <div className="bounding-box-layer">
          {mediaPipeBoxes.map((box, idx) => (
            <div 
              key={`mp-${idx}`} 
              className="bounding-box mp-box"
              style={{
                top: `${box.top}%`,
                left: `${100 - box.left - box.width}%`,
                width: `${box.width}%`,
                height: `${box.height}%`,
                borderColor: '#10b981',
                boxShadow: 'inset 0 0 15px rgba(16, 185, 129, 0.3), 0 0 15px rgba(16, 185, 129, 0.3)'
              }}
            >
              <div className="bounding-box-label" style={{background: '#10b981'}}>{box.label.toUpperCase()}</div>
            </div>
          ))}

          {gemmaBoxes.map((box, idx) => (
            <div 
              key={`gemma-${idx}`} 
              className="bounding-box"
              style={{
                top: `${box.top}%`,
                left: `${100 - box.left - box.width}%`,
                width: `${box.width}%`,
                height: `${box.height}%`
              }}
            >
              <div className="bounding-box-label">{box.label.toUpperCase()}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="ui-layer">
        <div className="top-nav">
          <div className="glass-panel brand-badge">
            <div className={`live-dot ${isAutoPilot ? 'autopilot-pulse' : ''}`} style={isAutoPilot ? {background: '#38bdf8', boxShadow: '0 0 12px #38bdf8'} : {}}></div>
            GEMMA 4 VISION OS <span className="status-text">M4 OPTIMIZED</span>
          </div>

          <div className="glass-panel model-selector">
            <select value={selectedModel} onChange={handleModelChange} disabled={isProcessing || isModelLoading || isAutoPilot}>
              {AVAILABLE_MODELS.map(m => (
                <option key={m} value={m}>{m.split('/').pop().replace('-it-4bit', '')}</option>
              ))}
            </select>
          </div>
        </div>

        <div className="bottom-hud">
          <div className="glass-panel controls-dock">
             <button 
                className={`action-btn ${isAutoPilot ? 'active-autopilot' : ''}`}
                onClick={toggleAutoPilot}
                disabled={isModelLoading}
                style={isAutoPilot ? {borderColor: '#38bdf8', color: '#38bdf8', background: 'rgba(56, 189, 248, 0.1)'} : {}}
              >
                <span className="icon">🚀</span>
                {isAutoPilot ? "DISABLE AUTO-PILOT" : "ENGAGE AUTO-PILOT"}
              </button>

            {actions.map(action => (
              <button 
                key={action.id} 
                className="action-btn"
                onClick={action.onClick}
                disabled={isProcessing || isModelLoading || isAutoPilot}
              >
                <span className="icon">{action.icon}</span>
                {action.label}
              </button>
            ))}
          </div>

          <div className="glass-panel terminal-panel">
            <div className="terminal-header">
              <span>System Output</span>
              <span>v1.0.4 {isAutoPilot ? '[PILOT ON]' : isProcessing ? '[WORKING...]' : '[IDLE]'}</span>
            </div>
            <div className="terminal-content">
              {resultText}
              {isProcessing && !isAutoPilot && <span className="blinking-cursor">_</span>}
            </div>
          </div>
        </div>
      </div>
    </>
  );
}

export default App;
