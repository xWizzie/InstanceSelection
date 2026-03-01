import { useState } from 'react';
import axios from 'axios';
import { BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from 'recharts';

interface BatchMetric {
  "Batch Start": number;
  "Batch End": number;
  "Accuracy": number;
  "Reduction Rate": number;
  "Active Set Length": number;
}

interface Config {
  algorithm: string;
  dataset_index: number;
  batch_size: number;
  homogeneity_threshold: number;
  max_clusters: number;
  accept_conf: number;
  discard_conf: number;
  k_neighbors_lwf: number;
  decay_rate: number;
  deletion_threshold: number;
  k_neighbors_pecs: number;
  p_min: number;
  p_max: number;
  shift_register_length: number;
  forgetting_rate: number;
  twf_threshold: number;
}

interface Result {
  algorithm: string;
  cpu_time_ms: number;
  instances_selected: number;
  total_instances: number;
  retention_rate: number;
  final_accuracy: number;
  batch_metrics: BatchMetric[];
}

function App() {
  const [config, setConfig] = useState<Config>({ 
    algorithm: 'aib', 
    dataset_index: 1, 
    batch_size: 100,
    homogeneity_threshold: 0.9,
    max_clusters: 15,
    accept_conf: 0.90,
    discard_conf: 0.75,
    k_neighbors_lwf: 3,
    decay_rate: 0.46,
    deletion_threshold: 0.04,
    k_neighbors_pecs: 5,
    p_min: 0.6,
    p_max: 0.4,
    shift_register_length: 20,
    forgetting_rate: 0.9,
    twf_threshold: 0.02
  });
  const [results, setResults] = useState<Result[]>([]);
  const [loading, setLoading] = useState<boolean>(false);

  const algorithms = ['aib', 'drhc', 'ib1', 'ib2', 'ib3', 'lwf', 'pecs', 'twf'];

  const handleRun = async () => {
    setLoading(true);
    try {
      const response = await axios.post<Result>('http://localhost:8000/api/run', config);
      setResults(prev => [...prev, response.data]);
    } catch (error: any) {
      // This will print the specific validation error from FastAPI
      console.error("Backend Error Detail:", error.response?.data?.detail); 
      alert(`Error: ${error.response?.data?.detail || "Check console"}`);
    } finally {
      setLoading(false);
    }
  };

  const updateConfig = (key: keyof Config, value: string | number) => {
    setConfig(prev => ({ ...prev, [key]: Number(value) }));
  };

  const latestResult = results[results.length - 1];

  return (
    <div style={{ padding: '2rem', fontFamily: 'sans-serif' }}>
      <h1>Instance Selection Dashboard</h1>
      
      <div style={{ marginBottom: '2rem', padding: '1rem', border: '1px solid #ccc' }}>
        <h3>Base Configuration</h3>
        <div style={{ display: 'flex', gap: '1rem', marginBottom: '1rem', flexWrap: 'wrap' }}>
          <label>
            Algorithm:
            <select 
              value={config.algorithm} 
              onChange={e => setConfig({...config, algorithm: e.target.value})}
              style={{ marginLeft: '0.5rem' }}
            >
              {algorithms.map(alg => <option key={alg} value={alg}>{alg.toUpperCase()}</option>)}
            </select>
          </label>
          
          <label>
            Dataset Index (1-14):
            <input type="number" min="1" max="14" value={config.dataset_index} onChange={e => updateConfig('dataset_index', e.target.value)} style={{ marginLeft: '0.5rem', width: '60px' }} />
          </label>

          <label>
            Batch Size:
            <input type="number" min="10" value={config.batch_size} onChange={e => updateConfig('batch_size', e.target.value)} style={{ marginLeft: '0.5rem', width: '80px' }} />
          </label>
        </div>

        <h3>Hyperparameters</h3>
        <div style={{ display: 'flex', gap: '1rem', marginBottom: '1rem', flexWrap: 'wrap', minHeight: '30px' }}>
          {config.algorithm === 'drhc' && (
            <>
              <label>Homogeneity Threshold: <input type="number" step="0.01" value={config.homogeneity_threshold} onChange={e => updateConfig('homogeneity_threshold', e.target.value)} style={{ width: '60px' }}/></label>
              <label>Max Clusters: <input type="number" value={config.max_clusters} onChange={e => updateConfig('max_clusters', e.target.value)} style={{ width: '60px' }}/></label>
            </>
          )}
          {config.algorithm === 'ib3' && (
            <>
              <label>Accept Conf: <input type="number" step="0.01" value={config.accept_conf} onChange={e => updateConfig('accept_conf', e.target.value)} style={{ width: '60px' }}/></label>
              <label>Discard Conf: <input type="number" step="0.01" value={config.discard_conf} onChange={e => updateConfig('discard_conf', e.target.value)} style={{ width: '60px' }}/></label>
            </>
          )}
          {config.algorithm === 'lwf' && (
            <>
              <label>K Neighbors: <input type="number" value={config.k_neighbors_lwf} onChange={e => updateConfig('k_neighbors_lwf', e.target.value)} style={{ width: '60px' }}/></label>
              <label>Decay Rate: <input type="number" step="0.01" value={config.decay_rate} onChange={e => updateConfig('decay_rate', e.target.value)} style={{ width: '60px' }}/></label>
              <label>Deletion Threshold: <input type="number" step="0.01" value={config.deletion_threshold} onChange={e => updateConfig('deletion_threshold', e.target.value)} style={{ width: '60px' }}/></label>
            </>
          )}
          {config.algorithm === 'pecs' && (
            <>
              <label>K Neighbors: <input type="number" value={config.k_neighbors_pecs} onChange={e => updateConfig('k_neighbors_pecs', e.target.value)} style={{ width: '60px' }}/></label>
              <label>P Min: <input type="number" step="0.01" value={config.p_min} onChange={e => updateConfig('p_min', e.target.value)} style={{ width: '60px' }}/></label>
              <label>P Max: <input type="number" step="0.01" value={config.p_max} onChange={e => updateConfig('p_max', e.target.value)} style={{ width: '60px' }}/></label>
              <label>Shift Reg Length: <input type="number" value={config.shift_register_length} onChange={e => updateConfig('shift_register_length', e.target.value)} style={{ width: '60px' }}/></label>
            </>
          )}
          {config.algorithm === 'twf' && (
            <>
              <label>Forgetting Rate: <input type="number" step="0.01" value={config.forgetting_rate} onChange={e => updateConfig('forgetting_rate', e.target.value)} style={{ width: '60px' }}/></label>
              <label>Threshold: <input type="number" step="0.01" value={config.twf_threshold} onChange={e => updateConfig('twf_threshold', e.target.value)} style={{ width: '60px' }}/></label>
            </>
          )}
          {['aib', 'ib1', 'ib2'].includes(config.algorithm) && (
            <span style={{ color: '#666' }}>No hyperparameters required for this algorithm.</span>
          )}
        </div>
        
        <button onClick={handleRun} disabled={loading} style={{ padding: '0.5rem 1rem' }}>
          {loading ? 'Running...' : 'Run Pipeline'}
        </button>
      </div>

      {latestResult && (
        <div style={{ marginBottom: '2rem', padding: '1rem', border: '1px solid #eee' }}>
          <h3>Batch-by-Batch Metrics: {latestResult.algorithm.toUpperCase()}</h3>
          <div style={{ display: 'flex', gap: '2rem', flexWrap: 'wrap' }}>
            <div>
              <h4>Accuracy progression</h4>
              <LineChart width={500} height={300} data={latestResult.batch_metrics}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="Batch End" label={{ value: 'Instances Processed', position: 'insideBottom', offset: -5 }} />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="Accuracy" stroke="#8884d8" />
              </LineChart>
            </div>
            <div>
              <h4>Reduction Rate progression</h4>
              <LineChart width={500} height={300} data={latestResult.batch_metrics}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="Batch End" label={{ value: 'Instances Processed', position: 'insideBottom', offset: -5 }} />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="Reduction Rate" stroke="#82ca9d" />
              </LineChart>
            </div>
          </div>
        </div>
      )}

      {results.length > 0 && (
        <div style={{ marginTop: '3rem' }}>
          <h3>Comparative Results Table</h3>
          <table style={{ width: '100%', borderCollapse: 'collapse', marginTop: '1rem' }}>
            <thead>
              <tr style={{ backgroundColor: '#f2f2f2', textAlign: 'left' }}>
                <th style={{ padding: '12px', border: '1px solid #ddd' }}>Algorithm</th>
                <th style={{ padding: '12px', border: '1px solid #ddd' }}>Dataset Index</th>
                <th style={{ padding: '12px', border: '1px solid #ddd' }}>Final Accuracy</th>
                <th style={{ padding: '12px', border: '1px solid #ddd' }}>Retention Rate</th>
                <th style={{ padding: '12px', border: '1px solid #ddd' }}>CPU Time (ms)</th>
              </tr>
            </thead>
            <tbody>
              {results.map((res, index) => (
                <tr key={index}>
                  <td style={{ padding: '12px', border: '1px solid #ddd', fontWeight: 'bold' }}>{res.algorithm.toUpperCase()}</td>
                  <td style={{ padding: '12px', border: '1px solid #ddd' }}>{config.dataset_index}</td>
                  <td style={{ padding: '12px', border: '1px solid #ddd' }}>{(res.final_accuracy * 100).toFixed(2)}%</td>
                  <td style={{ padding: '12px', border: '1px solid #ddd' }}>{(res.retention_rate * 100).toFixed(2)}%</td>
                  <td style={{ padding: '12px', border: '1px solid #ddd' }}>{res.cpu_time_ms.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default App;