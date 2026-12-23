import { useMetadata } from '../../hooks/useMetadata';

const pct = (share: number) => `${Math.round(share * 100)}%`;

function ModelQualityFigures() {
  const { data, isLoading } = useMetadata();
  if (isLoading) return <p>Loading the measured figures…</p>;
  const q = data?.quality;
  if (!q?.overall) return <p>The API isn't sending measured figures for this model right now.</p>;
  const money = new Intl.NumberFormat('en', { style: 'currency', currency: q.currency, maximumFractionDigits: 0 });
  return (
    <>
      <ul>
        <li>
          <strong>Typical error:</strong> half the estimates are within {q.overall.median_abs_pct_error.toFixed(1)}% of
          the real price
        </li>
        <li>
          <strong>Average miss:</strong> {money.format(q.overall.mae)}
        </li>
        <li>
          <strong>Within 20%:</strong> {pct(q.overall.share_within_20_pct)} of estimates
        </li>
      </ul>
      <p>
        Measured on {q.overall.n_rows} held-out listings ({q.test_rule}), leaving out {q.n_test_rows_refused} the
        API would refuse; trained on {q.n_train_rows}.
        {q.baseline &&
          ` The model it replaced scored ${q.baseline.median_abs_pct_error.toFixed(1)}% typical error on the same rows.`}
      </p>
    </>
  );
}

export function MachineLearningStory() {
  return (
    <div className="story-content">
      <h2>Machine Learning Pipeline</h2>

      <section>
        <h3>1. Data Collection</h3>
        <p>
          This project is built around Tunisian property data. The training pipeline is
          designed to ingest a Tunisian housing dataset and extract key features such as:
        </p>
        <ul>
          <li><strong>Area (m²)</strong> - Property size</li>
          <li><strong>Rooms</strong> - Number of bedrooms</li>
          <li><strong>Bathrooms</strong> - Number of bathrooms</li>
          <li><strong>Age</strong> - Property age in years</li>
          <li><strong>Location</strong> - Tunisian region or suburb</li>
        </ul>
      </section>

      <section>
        <h3>2. Data Cleaning & Preprocessing</h3>
        <p>
          Raw data should be cleaned with deterministic rules to reduce noisy labels and invalid
          listings. The notebook should apply location-aware sanity checks tailored to the Tunisian market:
        </p>
        <div className="code-block">
          <code>
            price_per_m2 = price / area<br/>
            if count(location) &lt;= 10: location = "other"<br/>
            keep if price_per_m2 fits location-specific bounds<br/>
            drop if area / rooms is implausibly low<br/>
            drop if bathrooms &gt;= rooms + 2
          </code>
        </div>
        <p>
          Age should be normalized from range strings using average semantics, i.e.
          <code> age = (a + b) / 2 </code> for inputs like <code>&quot;5-10&quot;</code>, and numeric casts for single values.
        </p>
        <p>
          A second location-specific consistency rule can remove listings where a higher-room property
          has lower <code>price_per_m2</code> than the local baseline, provided the sample count is large enough.
        </p>
      </section>

      <section>
        <h3>3. Model Training</h3>
        <p>
          <code>python -m ml.train</code> rebuilds every artifact from the CSV with fixed seeds. The model is
          ridge regression on the log of the price, so its errors are relative rather than absolute; the API
          turns its answer back into a price with <code>exp</code>. The ridge penalty is picked by
          cross-validation on the training rows only.
        </p>
        <div className="code-block">
          <code>
            minimize Σ(log yᵢ - xᵢ · w - b)² + α‖w‖²<br/>
            ŷ = exp(x · w + b)
          </code>
        </div>
      </section>

      <section>
        <h3>4. How Good Is It</h3>
        <p>
          The test rows are split off before any cleaning rule that learns from prices. Only fixed rules
          run before the split: a currency check, dropping rows with a missing field or an implausible
          room count, and removing duplicate listings. So no rule learns from the test
          rows, and none of them is thrown away for having an unusual price. Test rows the API would refuse
          (outside the trained input ranges) aren't scored. The figures below are read from <code>metrics.json</code>, which
          the training script writes, for the exact weights the API is serving.
        </p>
        <ModelQualityFigures />
      </section>

      <section>
        <h3>5. Feature Vector Contract</h3>
        <p>
          Inference strictly follows <code>columns.json</code> ordering. For each request:
        </p>
        <div className="code-block">
          <code>
            x = zeros(len(data_columns))<br/>
            x[idx("area")] = area<br/>
            x[idx("rooms")] = rooms<br/>
            x[idx("bathrooms")] = bathrooms<br/>
            x[idx("age")] = age<br/>
            x[idx(location)] = 1 (or idx("other") if unknown)
          </code>
        </div>
        <p>
          This guarantees deterministic mapping from API payloads to model input dimensions.
        </p>
      </section>

      <section>
        <h3>6. Notebook vs Production Runtime</h3>
        <p>
          The notebook helper function raises an error for unknown locations, while production backend
          inference is more robust: it falls back to the <code>other</code> one-hot column when available.
        </p>
        <p>
          This difference is intentional for API stability: exploratory notebook code is strict, runtime API
          code is fault-tolerant for unseen user input.
        </p>
      </section>

      <section>
        <h3>7. Secure Model Export</h3>
        <p>
          Instead of pickle/joblib, model parameters are exported with <strong>Safetensors</strong> using explicit keys:
        </p>
        <div className="code-block">
          <code>
            save_file({`{`}"coef": w, "intercept": [b]{`}`}, "tunisia_home_prices_model.safetensors")
          </code>
        </div>
        <p>
          The artifact set includes <code>columns.json</code> (feature ordering) and
          <code> model_metadata.json </code> (training metadata), making inference reproducible and safe.
        </p>
      </section>
    </div>
  );
}
