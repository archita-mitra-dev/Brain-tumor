import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const NAMES = { glioma: "Glioma", meningioma: "Meningioma", notumor: "No tumor", pituitary: "Pituitary tumor" };

async function api(path, options) {
  const res = await fetch("/api/scans" + path, options);
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || "The server didn't respond. Check that the api container is running.");
  return body;
}

function App() {
  const [scan, setScan] = useState(null);
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState("");
  const [heat, setHeat] = useState(70);

  const refresh = () => api("").then(setHistory).catch((e) => setError(e.message));
  useEffect(() => { refresh(); }, []);

  async function run(task) {
    setError("");
    try { await task(); } catch (e) { setError(e.message); }
    setBusy(null);
  }

  function upload(file) {
    if (!file || busy) return;
    const preview = URL.createObjectURL(file);
    setBusy(preview);
    run(async () => {
      const body = new FormData();
      body.append("file", file);
      setScan(await api("", { method: "POST", body }));
      await refresh();
    }).finally(() => URL.revokeObjectURL(preview));
  }

  const remove = () => run(async () => {
    await api("/" + scan.id, { method: "DELETE" });
    setScan(null);
    await refresh();
  });

  return (
    <main>
      <header>
        <h1>Lightbox</h1>
        <p>Hang a brain MRI slice and see what the model reads, and where it looked. A research demo, not a diagnosis.</p>
      </header>

      <div className="room">
        <section>
          <label className={"panel" + (busy ? " busy" : "")}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); upload(e.dataTransfer.files[0]); }}>
            <input type="file" accept="image/*" onChange={(e) => { upload(e.target.files[0]); e.target.value = ""; }} />
            <span className="film">
              {busy ? <img src={busy} alt="Scan being read" />
                : scan ? (<>
                  <img src={scan.original} alt="Uploaded scan" />
                  <img className="overlay" src={scan.heatmap} alt="Model attention heatmap" style={{ opacity: heat / 100 }} />
                </>) : <span className="hint">Drop a scan here<br />or click to choose one</span>}
            </span>
          </label>
          {scan && !busy && (
            <label className="slider">Heatmap strength
              <input type="range" min="0" max="100" value={heat} onChange={(e) => setHeat(Number(e.target.value))} />
            </label>
          )}
        </section>

        <section aria-live="polite">
          {error && <p className="error">{error}</p>}
          {busy ? <h2>Reading the scan…</h2> : scan ? (<>
            <h2>{NAMES[scan.prediction]}</h2>
            <p>{(scan.scores[scan.prediction] * 100).toFixed(1)}% model score for {scan.filename}</p>
            <ul>
              {Object.entries(scan.scores).sort((a, b) => b[1] - a[1]).map(([key, p]) => (
                <li key={key} className={key === scan.prediction ? "top" : ""}>
                  <span>{NAMES[key]}</span><span>{(p * 100).toFixed(1)}%</span>
                  <i style={{ width: p * 100 + "%" }} />
                </li>
              ))}
            </ul>
            <p className="muted">Warm areas influenced this result most. They don't outline a tumor.</p>
            <button onClick={remove}>Delete scan</button>
          </>) : <><h2>No film on the box</h2><p>Your result will appear here.</p></>}
        </section>
      </div>

      <section className="strip">
        <h3>Recent films</h3>
        {history.length === 0 && <p className="muted">Scans you read are saved here.</p>}
        <div>
          {history.map((item) => (
            <button key={item.id} aria-current={scan?.id === item.id}
              onClick={() => run(async () => setScan(await api("/" + item.id)))}>
              <img src={item.original} alt="" />{NAMES[item.prediction]}
            </button>
          ))}
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
