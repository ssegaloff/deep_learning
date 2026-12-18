import { useState } from 'react'
import { uploadMesh, uploadMeshUrl } from '../api'
import MeshViewer from './MeshViewer'
import { ProbabilityTable } from './PredictionPanel'

// the server's limit, repeated here only to answer early; the server still checks, since a browser check can be bypassed
const MAX_MB = 20

export default function UploadView() {
  // { status: 'loading' | 'done' | 'error', name, data?, message? }
  const [upload, setUpload] = useState(null)

  function onFile(e) {
    const file = e.target.files?.[0]
    // cleared so choosing the same file again still fires onChange (the input only reports changes)
    e.target.value = ''
    if (!file) return
    // quick answers for the two mistakes a person is most likely to make; anything subtler is the server's 422
    if (!file.name.toLowerCase().endsWith('.off')) {
      setUpload({ status: 'error', name: file.name, message: 'Choose a .off mesh file (the ModelNet format).' })
      return
    }
    if (file.size > MAX_MB * 2 ** 20) {
      setUpload({ status: 'error', name: file.name, message: `The file is larger than ${MAX_MB} MB.` })
      return
    }
    setUpload({ status: 'loading', name: file.name })
    uploadMesh(file)
      // functional update: if a second file was chosen meanwhile, the first one's late answer doesn't overwrite it
      .then((data) => setUpload((u) => (u?.name === file.name ? { status: 'done', name: file.name, data } : u)))
      .catch((err) => {
        // fastapi's detail is a readable sentence for our 413s and 422s; fall back to the full message otherwise
        const message = typeof err.detail === 'string' ? err.detail : err.message
        setUpload((u) => (u?.name === file.name ? { status: 'error', name: file.name, message } : u))
      })
  }

  const done = upload?.status === 'done'
  return (
    <div className="upload">
      <main className="main">
        {/* the server returns the mesh normalized exactly as the models saw it, so what's on screen is what was classified */}
        <MeshViewer url={done ? uploadMeshUrl(upload.data.id) : null} hint="Upload a .off file to classify it." />
      </main>
      <aside className="results">
        <h2>Classify your own mesh</h2>
        <p className="muted">
          A .off file is centered, scaled to the unit sphere, and sampled to 1,024 points, as the training data was;
          then every model predicts. The classes are ModelNet10's ten, so anything else will still get one of them.
        </p>
        {/* a real label around the input, so the whole text is clickable and screen readers name the control */}
        <label className="file">
          Choose a .off file
          <input type="file" accept=".off" onChange={onFile} disabled={upload?.status === 'loading'} />
        </label>
        {upload?.status === 'loading' && <p>Classifying {upload.name}…</p>}
        {upload?.status === 'error' && <p className="error">{upload.name}: {upload.message}</p>}
        {done && (
          <>
            <p className="muted">
              {upload.data.name}: {upload.data.n_vertices.toLocaleString()} vertices, {upload.data.n_faces.toLocaleString()} faces
            </p>
            <ProbabilityTable data={upload.data} />
          </>
        )}
      </aside>
    </div>
  )
}
