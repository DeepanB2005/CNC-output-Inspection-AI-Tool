import { useEffect, useMemo, useRef, useState } from 'react'
import './App.css'

const DEFAULT_PARAMS = {
  dp: 1.2,
  minDist: 60,
  param1: 50,
  param2: 40,
  minRadius: 30,
  maxRadius: 65,
  targetDiameter: 8,
  tolDiameter: 0.6,
  targetSpacing: 50,
  tolSpacing: 150,
  targetPlateLength: 180,
  targetPlateBreadth: 60,
  tolPlateLength: 10,
  tolPlateBreadth: 10,
}

const DETECTION_FIELDS = [
  { key: 'dp', label: 'DP', step: 0.1 },
  { key: 'minDist', label: 'Min Dist', step: 1 },
  { key: 'param1', label: 'Param 1', step: 1 },
  { key: 'param2', label: 'Param 2', step: 1 },
  { key: 'minRadius', label: 'Min Radius', step: 1 },
  { key: 'maxRadius', label: 'Max Radius', step: 1 },
]

const TARGET_FIELDS = [
  { key: 'targetDiameter', label: 'Target Diameter (mm)', step: 0.1 },
  { key: 'tolDiameter', label: 'Diameter Tol (mm)', step: 0.1 },
  { key: 'targetSpacing', label: 'Target Spacing (mm)', step: 0.1 },
  { key: 'tolSpacing', label: 'Spacing Tol (mm)', step: 0.1 },
  { key: 'targetPlateLength', label: 'Target Length (mm)', step: 0.1 },
  { key: 'targetPlateBreadth', label: 'Target Breadth (mm)', step: 0.1 },
  { key: 'tolPlateLength', label: 'Length Tol (mm)', step: 0.1 },
  { key: 'tolPlateBreadth', label: 'Breadth Tol (mm)', step: 0.1 },
]

const normalizeStatus = (status) => (status || 'unknown').toLowerCase()
const isPass = (status) => ['ok', 'pass', 'passed', 'within'].includes(normalizeStatus(status))
const statusLabel = (status) => {
  const norm = normalizeStatus(status)
  if (norm === 'ng') return 'OUT OF TOLERENCE'
  return norm.toUpperCase()
}

const PARTICLE_CONFIG = {
  particles: {
    number: { value: 110, density: { enable: true, value_area: 700 } },
    color: { value: '#f6f680' },
    shape: { type: 'circle' },
    opacity: { value: 0.28, random: true },
    size: { value: 3, random: true },
    line_linked: { enable: true, distance: 140, color: '#b9f7e9', opacity: 0.18, width: 1 },
    move: { enable: true, speed: 1.6, direction: 'none', out_mode: 'out' },
  },
  interactivity: {
    detect_on: 'canvas',
    events: { onhover: { enable: false }, onclick: { enable: false }, resize: true },
  },
  retina_detect: true,
}

// Lazy-load jsPDF from CDN when needed for PDF export
const loadJsPdf = () => {
  if (window.jspdf?.jsPDF) return Promise.resolve(window.jspdf.jsPDF)
  return new Promise((resolve, reject) => {
    const script = document.createElement('script')
    script.src = 'https://cdn.jsdelivr.net/npm/jspdf@2.5.1/dist/jspdf.umd.min.js'
    script.async = true
    script.onload = () => {
      if (window.jspdf?.jsPDF) {
        resolve(window.jspdf.jsPDF)
      } else {
        reject(new Error('jsPDF failed to load'))
      }
    }
    script.onerror = () => reject(new Error('Failed to load jsPDF'))
    document.body.appendChild(script)
  })
}

function App() {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [processedUrl, setProcessedUrl] = useState('')
  const [status, setStatus] = useState('idle')
  const [message, setMessage] = useState('')
  const [holes, setHoles] = useState([])
  const [distances, setDistances] = useState([])
  const [plate, setPlate] = useState(null)
  const [params, setParams] = useState(DEFAULT_PARAMS)
  const [isDragging, setIsDragging] = useState(false)
  const [resultFilter, setResultFilter] = useState('all')
  const [liveOn, setLiveOn] = useState(false)
  const [liveUrl, setLiveUrl] = useState('')
  const [measurementLog, setMeasurementLog] = useState([])
  const [measurementStatus, setMeasurementStatus] = useState('idle') // idle | connecting | connected | data | error
  const prevCountsRef = useRef({ holes: 0, distances: 0, plateLogged: false })
  const logListRef = useRef(null)

  const handleFile = (selected) => {
    const chosen = selected?.[0]
    if (!chosen) return

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }

    setFile(chosen)
    setPreviewUrl(URL.createObjectURL(chosen))
    setProcessedUrl('')
    setStatus('idle')
    setMessage('Ready to analyse')
    setHoles([])
    setDistances([])
    setPlate(null)
  }

  const onDrop = (event) => {
    event.preventDefault()
    setIsDragging(false)
    handleFile(event.dataTransfer.files)
  }

  const onDragOver = (event) => {
    event.preventDefault()
  }

  const runAnalysis = async () => {
    if (!file) {
      setMessage('Please choose an image first')
      return
    }

    const formData = new FormData()
    formData.append('file', file)
    formData.append('dp', params.dp)
    formData.append('minDist', params.minDist)
    formData.append('param1', params.param1)
    formData.append('param2', params.param2)
    formData.append('minRadius', params.minRadius)
    formData.append('maxRadius', params.maxRadius)
    formData.append('targetDiameter', params.targetDiameter)
    formData.append('tolDiameter', params.tolDiameter)
    formData.append('targetSpacing', params.targetSpacing)
    formData.append('tolSpacing', params.tolSpacing)
    formData.append('targetPlateLength', params.targetPlateLength)
    formData.append('targetPlateBreadth', params.targetPlateBreadth)
    formData.append('tolPlateLength', params.tolPlateLength)
    formData.append('tolPlateBreadth', params.tolPlateBreadth)

    setStatus('processing')
    setMessage('Analysing...')

    try {
      const response = await fetch('http://localhost:8000/api/process', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        throw new Error(`Upload failed: ${response.statusText}`)
      }

      const data = await response.json()
      if (!data?.image_base64) {
        throw new Error('No image returned')
      }

      const url = `data:image/jpeg;base64,${data.image_base64}`
      setProcessedUrl(url)
      setHoles(data.holes || [])
      setDistances(data.distances || [])
      setPlate(data.plate || null)
      setStatus('done')
      setMessage('Analysis complete')

      // push a snapshot of the analysis into the live log for immediate feedback
      const tsLabel = new Date().toLocaleTimeString()
      const updates = []
      if (Array.isArray(data.holes)) {
        data.holes.forEach((h) => {
          updates.push(`(analysis) Hole ${h.id}: ${h.diameter_mm} mm (${statusLabel(h.status)})`)
        })
      }
      if (Array.isArray(data.distances)) {
        data.distances.forEach((d) => {
          updates.push(`(analysis) Distance H${d.from_id}-H${d.to_id}: ${d.distance_mm} mm (${statusLabel(d.status)})`)
        })
      }
      if (data.plate) {
        updates.push(`(analysis) Plate length: ${data.plate.width_mm} mm (${statusLabel(data.plate.length_status)})`)
        updates.push(`(analysis) Plate breadth: ${data.plate.height_mm} mm (${statusLabel(data.plate.breadth_status)})`)
      }
      if (updates.length) {
        setMeasurementLog((prev) => {
          const next = [
            ...prev,
            ...updates.map((text, idx) => ({ id: `${Date.now()}-analysis-${idx}`, text: `[${tsLabel}] ${text}` })),
          ]
          return next.slice(-200)
        })
        setMeasurementStatus('data')
      }
    } catch (error) {
      console.error(error)
      setStatus('error')
      setMessage(error.message || 'Something went wrong')
    }
  }

  const resetAll = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }

    setFile(null)
    setPreviewUrl('')
    setProcessedUrl('')
    setMessage('')
    setStatus('idle')
    setHoles([])
    setDistances([])
    setPlate(null)
    setParams(DEFAULT_PARAMS)
    setResultFilter('all')

    if (inputRef.current) {
      inputRef.current.value = ''
    }
  }

  const setNumericParam = (key, value) => {
    const numeric = Number(value)
    setParams((prev) => ({ ...prev, [key]: Number.isFinite(numeric) ? numeric : 0 }))
  }

  const holeStats = useMemo(() => {
    const pass = holes.filter((item) => isPass(item.status)).length
    return { total: holes.length, pass, fail: holes.length - pass }
  }, [holes])

  const distanceStats = useMemo(() => {
    const pass = distances.filter((item) => isPass(item.status)).length
    return { total: distances.length, pass, fail: distances.length - pass }
  }, [distances])

  const filteredHoles = useMemo(() => {
    if (resultFilter === 'all') return holes
    return holes.filter((h) => (resultFilter === 'pass' ? isPass(h.status) : !isPass(h.status)))
  }, [holes, resultFilter])

  const filteredDistances = useMemo(() => {
    if (resultFilter === 'all') return distances
    return distances.filter((d) => (resultFilter === 'pass' ? isPass(d.status) : !isPass(d.status)))
  }, [distances, resultFilter])

  const downloadResultsCsv = () => {
    if (!holes.length && !distances.length && !plate) {
      setMessage('Run analysis before exporting CSV')
      return
    }

    const rows = []

    if (holes.length) {
      rows.push('Section,Hole Id,Diameter (mm),Status')
      holes.forEach((h) => {
        rows.push(['Hole', `H${h.id}`, h.diameter_mm, statusLabel(h.status)].join(','))
      })
      rows.push('')
    }

    if (distances.length) {
      rows.push('Section,From-To,Distance (mm),Status')
      distances.forEach((d) => {
        rows.push(['Distance', `H${d.from_id}-H${d.to_id}`, d.distance_mm, statusLabel(d.status)].join(','))
      })
      rows.push('')
    }

    if (plate) {
      rows.push('Section,Metric,Value (mm),Status')
      rows.push(['Plate', 'Length', plate.width_mm, statusLabel(plate.length_status)].join(','))
      rows.push(['Plate', 'Breadth', plate.height_mm, statusLabel(plate.breadth_status)].join(','))
    }

    const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'inspection-results.csv'
    link.click()
    URL.revokeObjectURL(url)
  }

  const generateReportPdf = async () => {
    if (!holes.length && !distances.length && !plate && !processedUrl) {
      setMessage('Run analysis before exporting a report')
      return
    }

    try {
      const jsPDF = await loadJsPdf()
      const doc = new jsPDF()
      let y = 12

      const addLine = (text) => {
        doc.text(text, 10, y)
        y += 6
        if (y > 280) {
          doc.addPage()
          y = 12
        }
      }

      doc.setFontSize(16)
      doc.text('CNC Plate Inspection Report', 10, y)
      y += 8
      doc.setFontSize(10)
      addLine(`Generated: ${new Date().toLocaleString()}`)
      addLine(`Overall Status: ${overallPass === null ? 'N/A' : overallPass ? 'PASS' : 'FAIL'}`)
      addLine(`Holes: ${holeStats.pass}/${holeStats.total} pass`)
      addLine(`Distances: ${distanceStats.pass}/${distanceStats.total} pass`)
      addLine(`Plate length: ${plate?.width_mm ?? 'NA'} (${statusLabel(plate?.length_status || 'unknown')})`)
      addLine(`Plate breadth: ${plate?.height_mm ?? 'NA'} (${statusLabel(plate?.breadth_status || 'unknown')})`)

      addLine('Fail Reasons:')
      const reasons = []
      holes.forEach((h) => {
        if (!isPass(h.status)) reasons.push(`Hole ${h.id}: ${h.diameter_mm} mm (${statusLabel(h.status)})`)
      })
      distances.forEach((d) => {
        if (!isPass(d.status)) reasons.push(`Distance H${d.from_id}-H${d.to_id}: ${d.distance_mm} mm (${statusLabel(d.status)})`)
      })
      if (plate) {
        if (!isPass(plate.length_status)) reasons.push(`Plate length out of tolerance: ${plate.width_mm} mm`)
        if (!isPass(plate.breadth_status)) reasons.push(`Plate breadth out of tolerance: ${plate.height_mm} mm`)
      }

      if (!reasons.length) {
        addLine('  None. All measurements within tolerance.')
      } else {
        reasons.forEach((r) => addLine(`  - ${r}`))
      }

      if (processedUrl) {
        if (y > 180) {
          doc.addPage()
          y = 12
        }
        addLine('Processed Output Image:')
        const imgType = processedUrl.startsWith('data:image/png') ? 'PNG' : 'JPEG'
        // Fit image within page width
        const imgWidth = 180
        const imgHeight = 100
        doc.addImage(processedUrl, imgType, 10, y, imgWidth, imgHeight)
        y += imgHeight + 6
      }

      doc.save('inspection-report.pdf')
    } catch (err) {
      console.error(err)
      setMessage(err.message || 'Could not generate PDF')
    }
  }

  const holesPass = holes.length ? holes.every((h) => isPass(h.status)) : null
  const distancesPass = distances.length ? distances.every((d) => isPass(d.status)) : null
  const platePass = plate ? isPass(plate.length_status) && isPass(plate.breadth_status) : null

  const [failCount, setFailCount] = useState(0)
  const prevOverallRef = useRef(null)

  // Overall status only when at least one category is present; requires every available category to pass
  const overallPass = useMemo(() => {
    const present = [holesPass, distancesPass, platePass].filter((val) => val !== null)
    if (!present.length) return null
    return present.every(Boolean)
  }, [holesPass, distancesPass, platePass])
  const statusTone = status === 'done' ? 'success' : status === 'error' ? 'error' : status === 'processing' ? 'running' : 'idle'

  useEffect(() => {
    const initParticles = () => {
      if (window.particlesJS) {
        window.particlesJS('particles-bg', PARTICLE_CONFIG)
      }
    }

    if (!window.particlesJS) {
      const script = document.createElement('script')
      script.src = 'https://cdn.jsdelivr.net/npm/particles.js@2.0.0/particles.min.js'
      script.async = true
      script.onload = initParticles
      document.body.appendChild(script)
      return () => {
        document.body.removeChild(script)
      }
    }

    initParticles()
  }, [])

  useEffect(() => {
    if (liveOn) {
      setLiveUrl(`http://localhost:8000/video_feed?ts=${Date.now()}`)
    } else {
      setLiveUrl('')
    }
  }, [liveOn])

  useEffect(() => {
    if (!liveOn) {
      setMeasurementStatus(measurementLog.length ? 'data' : 'idle')
      return undefined
    }

    setMeasurementStatus('connecting')
    const es = new EventSource('http://localhost:8000/live_measurements')

    es.onopen = () => {
      setMeasurementStatus('connected')
    }

    es.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        const tsLabel = data.timestamp ? new Date(data.timestamp).toLocaleTimeString() : new Date().toLocaleTimeString()
        const updates = []

        if (data.plate_id) {
          updates.push(`Plate ${data.plate_id} measured`)
        }

        if (Array.isArray(data.holes)) {
          data.holes.forEach((h) => {
            updates.push(`Hole ${h.id}: ${h.diameter_mm} mm (${h.status || 'NA'})`)
          })
        }

        if (Array.isArray(data.distances)) {
          data.distances.forEach((d) => {
            updates.push(`Distance H${d.from_id}-H${d.to_id}: ${d.distance_mm} mm`)
          })
        }

        if (updates.length) {
          setMeasurementLog((prev) => {
            const next = [
              ...prev,
              ...updates.map((text, idx) => ({ id: `${data.timestamp || Date.now()}-${idx}`, text: `[${tsLabel}] ${text}` })),
            ]
            return next.slice(-200)
          })
          setMeasurementStatus('data')
        }
      } catch (err) {
        console.error('SSE parse error', err)
      }
    }

    es.onerror = () => {
      es.close()
      setMeasurementStatus('error')
    }

    return () => es.close()
  }, [liveOn])

  useEffect(() => {
    if (status !== 'done') {
      prevCountsRef.current = { holes: 0, distances: 0, plateLogged: false }
      return
    }

    const updates = []

    if (holes.length > prevCountsRef.current.holes) {
      const newHoles = holes.slice(prevCountsRef.current.holes)
      newHoles.forEach((h) => {
        updates.push(`Hole ${h.id}: ${h.diameter_mm} mm (${statusLabel(h.status)})`)
      })
    }

    if (distances.length > prevCountsRef.current.distances) {
      const newDistances = distances.slice(prevCountsRef.current.distances)
      newDistances.forEach((d) => {
        updates.push(`Distance H${d.from_id}-H${d.to_id}: ${d.distance_mm} mm (${statusLabel(d.status)})`)
      })
    }

    if (plate && !prevCountsRef.current.plateLogged) {
      updates.push(`Plate length: ${plate.width_mm} mm (${statusLabel(plate.length_status)})`)
      updates.push(`Plate breadth: ${plate.height_mm} mm (${statusLabel(plate.breadth_status)})`)
    }

    if (updates.length) {
      const timestamp = new Date().toLocaleTimeString()
      setMeasurementLog((prev) => {
        const next = [
          ...prev,
          ...updates.map((text, idx) => ({ id: `${Date.now()}-${idx}`, text: `[${timestamp}] ${text}` })),
        ]
        return next.slice(-200)
      })
    }

    prevCountsRef.current = {
      holes: holes.length,
      distances: distances.length,
      plateLogged: Boolean(plate),
    }
  }, [holes, distances, plate, status])

  // Track consecutive fail results once per completed analysis
  useEffect(() => {
    // Only react when a run transitions into "done"
    const justCompleted = status === 'done' && prevOverallRef.current !== 'done'
    if (justCompleted) {
      if (overallPass === false) {
        setFailCount((count) => count + 1)
      } else if (overallPass === true) {
        setFailCount(0)
      }
    }

    // Store marker to detect the next transition
    if (status === 'done') {
      prevOverallRef.current = 'done'
    } else if (status === 'idle' && overallPass === null) {
      // Reset when user fully clears the session
      setFailCount(0)
      prevOverallRef.current = null
    } else {
      prevOverallRef.current = status
    }
  }, [overallPass, status])

  useEffect(() => {
    if (logListRef.current) {
      const el = logListRef.current
      el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
    }
  }, [measurementLog])

  return (
    <div className="app-shell">
      <div id="particles-bg" className="particles-bg" />
      <div className="app-glow app-glow-left" />
      <div className="app-glow app-glow-right" />

      <header className="hero">
        <p className="eyebrow">Precision Inspection</p>
        <h1>CNC Plate Analyser</h1>
        <p className="hero-copy">
          Upload a plate image, run automated checks, and review hole, spacing, and plate measurements in one dashboard.
        </p>

      </header>

      <section className="top-grid">
        <div className="glass-card upload-card">
          <div className="card-heading">
            <h2>Upload Image</h2>
            <p>Drop or browse an image to start inspection.</p>
          </div>

          <div
            className={`dropzone ${isDragging ? 'is-dragging' : ''}`}
            onDrop={onDrop}
            onDragOver={onDragOver}
            onDragEnter={() => setIsDragging(true)}
            onDragLeave={() => setIsDragging(false)}
            onClick={() => inputRef.current?.click()}
          >
            {previewUrl ? (
              <>
                <p className="muted">Selected File</p>
                <img src={previewUrl} alt="Selected upload" className="preview" />
                <p className="filename">{file?.name}</p>
              </>
            ) : (
              <>
                <p className="muted">Drag and drop or click to choose</p>
                <p className="filename">PNG / JPG up to 10MB</p>
              </>
            )}
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              className="file-input"
              onChange={(e) => handleFile(e.target.files)}
            />
          </div>

          <div className="actions">
            <button className="primary" onClick={runAnalysis} disabled={status === 'processing'}>
              {status === 'processing' ? 'Analysing...' : 'Run Analysis'}
            </button>
            <button className="ghost" onClick={resetAll}>
              Reset
            </button>
            {processedUrl && (
              <a className="ghost as-link" href={processedUrl} download="analysis-result.jpg">
                Download Result
              </a>
            )}
          </div>

          {message && <div className={`status-pill ${statusTone}`}>{message}</div>}

          <div className="live-feed">
            <h3>Live Camera</h3>
            <p className="muted">Webcam stream (uses /video_feed)</p>
            <div className="actions">
              <button
                className="ghost"
                onClick={() => setLiveOn((prev) => !prev)}
              >
                {liveOn ? 'Stop Live' : 'Start Live'}
              </button>
            </div>
            {liveOn && liveUrl ? (
              <img key={liveUrl} src={liveUrl} alt="Live camera feed" className="frame live-frame" />
            ) : (
              <div className="placeholder">Live feed is off</div>
            )}
            <div className="live-measurements">
              <div className="live-measurements-head">
                <h4>Live Measurements </h4>
                <span className={`live-measurements-count status-${measurementStatus}`}>
                  {measurementStatus === 'connecting' && 'Connecting...'}
                  {measurementStatus === 'connected' && 'Listening'}
                  {measurementStatus === 'data' && `${measurementLog.length} entries`}
                  {measurementStatus === 'idle' && 'Waiting for data'}
                  {measurementStatus === 'error' && 'Disconnected'}
                </span>
              </div>
              <ul className="live-measurements-list" ref={logListRef}>
                {measurementLog.length ? (
                  measurementLog.map((entry) => <li key={entry.id}>{entry.text}</li>)
                ) : (
                  <li className="muted">Measurements will appear here</li>
                )}
              </ul>
            </div>
          </div>
        </div>

        <div className="glass-card controls-card">
          <div className="card-heading">
            <h2>Controls</h2>
            <p>Adjust detection and tolerance parameters.</p>
          </div>

          <div className="param-section">
            <h3>Detection</h3>
            <div className="param-grid">
              {DETECTION_FIELDS.map(({ key, label, step }) => (
                <label key={key} className="param">
                  <span>{label}</span>
                  <input
                    type="number"
                    step={step}
                    value={params[key]}
                    onChange={(e) => setNumericParam(key, e.target.value)}
                  />
                </label>
              ))}
            </div>
          </div>

          <div className="param-section">
            <h3>Targets and Tolerances</h3>
            <div className="param-grid">
              {TARGET_FIELDS.map(({ key, label, step }) => (
                <label key={key} className="param">
                  <span>{label}</span>
                  <input
                    type="number"
                    step={step}
                    value={params[key]}
                    onChange={(e) => setNumericParam(key, e.target.value)}
                  />
                </label>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section className="result-grid">
        <div className="glass-card">
          <div className="card-heading">
            <h2>Input Preview</h2>
          </div>
          {previewUrl ? (
            <img src={previewUrl} alt="Input" className="frame" />
          ) : (
            <div className="placeholder">Waiting for upload</div>
          )}
        </div>

        <div className="glass-card">
          <div className="card-heading">
            <h2>Processed Output</h2>
          </div>
          {processedUrl ? (
            <img src={processedUrl} alt="Processed" className="frame" />
          ) : (
            <div className="placeholder">Run analysis to see results</div>
          )}
        </div>
      </section>
              <div className="hero-metrics">
          <div className="metric-chip">
            <span>Total Holes</span>
            <strong>{holeStats.total}</strong>
          </div>
          <div className="metric-chip">
            <span>Total Distances</span>
            <strong>{distanceStats.total}</strong>
          </div>
          <div className="metric-chip">
            <span>Plate Status</span>
            <strong>{overallPass === null ? 'N/A' : overallPass ? 'PASS' : 'FAIL'}</strong>
          </div>
        </div>

      <div className="glass-card fail-bar mt-5">
        <div className="fail-bar-head">
          <h3>Fail Count</h3>
          <span className="muted">Resets on a passing run</span>
        </div>
        <div className="fail-bar-track">
          <div
            className="fail-bar-fill"
            style={{ width: `${Math.min(failCount, 3) / 3 * 100}%` }}
          >
            <span className="fail-bar-label">{failCount} / 3</span>
          </div>
        </div>
        {failCount >= 3 && (
          <div className="alert warning bg-red-700 rounded p-1">
            Repeated failures detected. Check detection parameters or verify CNC production measurements.
          </div>
        )}
      </div>

      <section className="glass-card insights">
        <div className="insights-head">
          <h2>Inspection Results</h2>
          <div className="filter-row">
            {['all', 'pass', 'fail'].map((option) => (
              <button
                key={option}
                className={`filter-btn ${resultFilter === option ? 'active' : ''}`}
                onClick={() => setResultFilter(option)}
              >
                {option.toUpperCase()}
              </button>
            ))}
          </div>
          <button
            className="ghost"
            onClick={downloadResultsCsv}
            disabled={!holes.length && !distances.length && !plate}
          >
            Download CSV
          </button>
          <button
            className="ghost"
            onClick={generateReportPdf}
            disabled={!holes.length && !distances.length && !plate && !processedUrl}
          >
            Download Report PDF
          </button>
        </div>

        <div className="stats-grid">
          <div className="data-block">
            <h3>Holes</h3>
            {filteredHoles.length ? (
              <ul className="list">
                {filteredHoles.map((h) => (
                  <li key={h.id}>
                    <span>Hole {h.id}: {h.diameter_mm} mm</span>
                    <span className={`pill ${isPass(h.status) ? 'pass' : 'fail'}`}>{statusLabel(h.status)}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <div className="placeholder">No holes for this filter</div>
            )}
          </div>

          <div className="data-block">
            <h3>Distances</h3>
            {filteredDistances.length ? (
              <ul className="list">
                {filteredDistances.map((d, idx) => (
                  <li key={`${d.from_id}-${d.to_id}-${idx}`}>
                    <span>H{d.from_id} to H{d.to_id}: {d.distance_mm} mm</span>
                    <span className={`pill ${isPass(d.status) ? 'pass' : 'fail'}`}>{statusLabel(d.status)}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <div className="placeholder">No distances for this filter</div>
            )}
          </div>

          <div className="data-block">
            <h3>Plate</h3>
            {plate ? (
              <div className="plate-details">
                <p>
                  Length: {plate.width_mm} mm
                  {plate.tolerance_length_mm !== undefined && (
                    <span className="muted"> (tol ±{plate.tolerance_length_mm} mm)</span>
                  )}
                  <span className={`pill inline ${isPass(plate.length_status) ? 'pass' : 'fail'}`}>
                    {statusLabel(plate.length_status)}
                  </span>
                </p>
                <p>
                  Breadth: {plate.height_mm} mm
                  {plate.tolerance_breadth_mm !== undefined && (
                    <span className="muted"> (tol ±{plate.tolerance_breadth_mm} mm)</span>
                  )}
                  <span className={`pill inline ${isPass(plate.breadth_status) ? 'pass' : 'fail'}`}>
                    {statusLabel(plate.breadth_status)}
                  </span>
                </p>
              </div>
            ) : (
              <div className="placeholder">Awaiting detection</div>
            )}
          </div>
        </div>
      </section>

      <footer className="footer">
        <p>
          Pass Summary: {holeStats.pass}/{holeStats.total} holes, {distanceStats.pass}/{distanceStats.total} distances.
        </p>
      </footer>
    </div>
  )
}

export default App
