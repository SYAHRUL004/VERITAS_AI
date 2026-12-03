import { useMemo, useState } from 'react'
import { Activity, FileText, ShieldCheck, Sparkles, Upload, RotateCcw, AlertTriangle } from 'lucide-react'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

type Sentence = { sentence: string; ai_probability: number; human_probability: number; label: string }
type Result = {
  classification: string; ai_probability: number; human_probability: number
  word_count: number; sentence_count: number; model_name: string; model_version: string
  sentence_analysis: Sentence[]; disclaimer: string
}

function percent(value: number) { return `${Math.round(value * 100)}%` }

export default function App() {
  const [text, setText] = useState('')
  const [result, setResult] = useState<Result | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const wordCount = useMemo(() => text.trim() ? text.trim().split(/\s+/).length : 0, [text])

  async function analyze() {
    setError(''); setResult(null)
    if (wordCount < 80) { setError('Masukkan minimal 80 kata untuk menjalankan analisis.'); return }
    setLoading(true)
    try {
      const response = await fetch(`${API}/api/v1/detect`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      })
      const body = await response.json()
      if (!response.ok) throw new Error(body.detail || 'Analisis gagal dijalankan.')
      setResult(body)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Tidak dapat terhubung ke server.')
    } finally { setLoading(false) }
  }

  async function uploadFile(file?: File) {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.txt')) {
      setError('Versi MVP ini mendukung unggahan .txt. Untuk DOCX, tambahkan parser dokumen pada backend.')
      return
    }
    setText(await file.text()); setResult(null); setError('')
  }

  const label = result?.classification === 'AI' ? 'Cenderung AI' :
    result?.classification === 'HUMAN' ? 'Cenderung manusia' : 'Belum dapat dipastikan'

  return <div className="app-shell">
    <header className="topbar">
      <a className="brand" href="#"><span className="brand-icon"><ShieldCheck size={20}/></span> VERITAS<span className="brand-ai">AI</span></a>
      <nav><a href="#detector">Detector</a><a href="#how">Cara kerja</a><span className="status"><i/> Indonesian NLP</span></nav>
    </header>

    <main>
      <section className="hero">
        <div className="eyebrow"><Sparkles size={14}/> INDONESIAN AI CONTENT DETECTOR</div>
        <h1>Kenali pola di balik<br/><em>setiap tulisan.</em></h1>
        <p>Analisis karakteristik teks untuk memperkirakan apakah tulisan memiliki pola yang menyerupai AI atau manusia.</p>
      </section>

      <section className="workspace" id="detector">
        <div className="section-head">
          <div><div className="kicker">CONTENT ANALYSIS</div><h2>Analisis teks</h2></div>
          <span className="private-note"><ShieldCheck size={14}/> Teks tidak disimpan</span>
        </div>
        <div className="editor">
          <div className="editor-toolbar"><span><FileText size={15}/> Dokumen baru</span><label className="upload"><Upload size={14}/> Unggah TXT<input type="file" accept=".txt,text/plain" onChange={e => uploadFile(e.target.files?.[0])}/></label></div>
          <textarea value={text} onChange={e => {setText(e.target.value); setResult(null)}} placeholder="Tempel atau ketik teks berbahasa Indonesia yang ingin dianalisis di sini..."/>
          <div className="editor-footer"><span>{wordCount.toLocaleString('id-ID')} kata</span><span>{text.length.toLocaleString('id-ID')} karakter</span></div>
        </div>
        {error && <div className="error"><AlertTriangle size={16}/>{error}</div>}
        <button className="analyze" onClick={analyze} disabled={loading || !text.trim()}>
          {loading ? <><span className="spinner"/> Menganalisis...</> : <><Activity size={17}/> Analisis teks</>}
        </button>
        <p className="min-note">Minimal 80 kata · Bahasa Indonesia · Model harus dilatih sebelum digunakan</p>
      </section>

      {result && <section className="results">
        <div className="section-head"><div><div className="kicker">DETECTION REPORT</div><h2>Hasil analisis</h2></div><button className="reset" onClick={() => {setResult(null); setText('')}}><RotateCcw size={14}/> Analisis baru</button></div>
        <div className="result-grid">
          <div className="score-card">
            <div className="kicker">ESTIMASI KLASIFIKASI</div>
            <div className="score" style={{'--score': `${result.ai_probability * 100}%`} as React.CSSProperties}><div><strong>{percent(result.ai_probability)}</strong><small>AI likelihood</small></div></div>
            <h3>{label}</h3>
            <p>Probabilitas model, bukan bukti kepengarangan.</p>
          </div>
          <div className="metrics-card">
            <div className="metric"><span>Estimasi AI</span><strong>{percent(result.ai_probability)}</strong><div className="bar"><i style={{width: percent(result.ai_probability)}}/></div></div>
            <div className="metric"><span>Estimasi manusia</span><strong>{percent(result.human_probability)}</strong><div className="bar human"><i style={{width: percent(result.human_probability)}}/></div></div>
            <div className="facts"><div><small>Jumlah kata</small><b>{result.word_count}</b></div><div><small>Jumlah kalimat</small><b>{result.sentence_count}</b></div><div><small>Model</small><b>{result.model_version}</b></div></div>
          </div>
        </div>
        <div className="sentence-card">
          <div className="sentence-title"><div><div className="kicker">SENTENCE REVIEW</div><h3>Analisis per kalimat</h3></div><span className="tag">Eksploratif</span></div>
          <p className="subtle">Skor kalimat dihitung dengan menerapkan classifier dokumen pada kalimat secara terpisah. Ini belum merupakan atribusi sumber per kalimat yang tervalidasi.</p>
          {result.sentence_analysis.length === 0 ? <p className="subtle">Tidak ada kalimat yang cukup panjang untuk ditampilkan.</p> :
            result.sentence_analysis.map((s, i) => <div className="sentence-row" key={i}>
              <span className={`dot ${s.label === 'AI-like' ? 'red' : s.label === 'Human-like' ? 'green' : 'yellow'}`}/>
              <div><p>{s.sentence}</p><small>{s.label} · Estimasi AI {percent(s.ai_probability)}</small></div>
            </div>)}
        </div>
        <div className="disclaimer"><AlertTriangle size={17}/><p>{result.disclaimer}</p></div>
      </section>}

      <section className="how" id="how"><div className="kicker">TRANSPARANSI</div><h2>Bagaimana VERITAS AI bekerja?</h2><div className="how-grid">
        <article><span>01</span><h3>Ekstraksi pola</h3><p>Representasi kata dan karakter diproses menggunakan TF-IDF.</p></article>
        <article><span>02</span><h3>Klasifikasi</h3><p>Classifier mempelajari perbedaan pola dari contoh teks berlabel manusia dan AI.</p></article>
        <article><span>03</span><h3>Estimasi</h3><p>Model menghasilkan probabilitas yang perlu ditafsirkan dengan mempertimbangkan keterbatasannya.</p></article>
      </div></section>
    </main>
    <footer><a className="brand" href="#"><span className="brand-icon"><ShieldCheck size={17}/></span> VERITAS<span className="brand-ai">AI</span></a><span>Research MVP · v0.1.0</span></footer>
  </div>
}
