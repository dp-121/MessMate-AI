import { useEffect, useMemo, useState } from "react";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:5000"
).replace(/\/+$/, "");

const initialForm = {
  week: "",
  center_id: "",
  meal_id: "",
  checkout_price: "",
  base_price: "",
  emailer_for_promotion: "0",
  homepage_featured: "0",
};

function LogoMark() {
  return (
    <div className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 42 42" role="presentation">
        <path
          d="M7 25.8c4.2-7.5 8.7-11.2 14-11.2 5 0 8.3 2.8 14 2.8M8 31c4-5.3 8.4-7.9 13.2-7.9 4.7 0 8.6 2 12.8 6"
          fill="none"
          stroke="currentColor"
          strokeLinecap="round"
          strokeWidth="2.8"
        />
        <circle cx="21" cy="10" r="2.1" fill="currentColor" />
      </svg>
    </div>
  );
}

function ArrowUpRight() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M5 15 15 5M6 5h9v9" fill="none" stroke="currentColor" strokeWidth="1.7" />
    </svg>
  );
}

function App() {
  const [options, setOptions] = useState(null);
  const [optionsError, setOptionsError] = useState("");
  const [form, setForm] = useState(initialForm);
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE_URL}/options`)
      .then(async (response) => {
        const body = await response.json();
        if (!response.ok) {
          throw new Error(body?.error?.message || "Could not load model input options.");
        }
        return body;
      })
      .then((body) => {
        if (active) setOptions(body);
      })
      .catch(() => {
        if (active) {
          setOptionsError(
            "The local prediction service is unavailable. Start the Flask API and reload this page.",
          );
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const selectedCenter = useMemo(
    () => options?.centers.find((item) => String(item.center_id) === form.center_id),
    [options, form.center_id],
  );
  const selectedMeal = useMemo(
    () => options?.meals.find((item) => String(item.meal_id) === form.meal_id),
    [options, form.meal_id],
  );

  const checkoutPrice = Number(form.checkout_price);
  const basePrice = Number(form.base_price);
  const validPrices =
    Number.isFinite(checkoutPrice) &&
    Number.isFinite(basePrice) &&
    basePrice > 0;
  const priceDiscountPct = validPrices
    ? Math.max(-1, Math.min(1, (basePrice - checkoutPrice) / basePrice))
    : null;
  const priceRatio = validPrices
    ? Math.max(0, Math.min(2, checkoutPrice / basePrice))
    : null;
  const weekBeyondTraining =
    Number(form.week) > (options?.week.training_max ?? 116);

  function updateField(event) {
    const { name, value } = event.target;
    setForm((current) => ({ ...current, [name]: value }));
    setPrediction(null);
    setError("");
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setPrediction(null);
    setError("");

    if (!selectedCenter || !selectedMeal) {
      setError("Choose a fulfilment centre and meal before requesting a forecast.");
      return;
    }

    const payload = {
      week: Number(form.week),
      center_id: selectedCenter.center_id,
      meal_id: selectedMeal.meal_id,
      checkout_price: checkoutPrice,
      base_price: basePrice,
      emailer_for_promotion: Number(form.emailer_for_promotion),
      homepage_featured: Number(form.homepage_featured),
      category: selectedMeal.category,
      cuisine: selectedMeal.cuisine,
      city_code: selectedCenter.city_code,
      region_code: selectedCenter.region_code,
      center_type: selectedCenter.center_type,
      op_area: selectedCenter.op_area,
      price_discount_pct: priceDiscountPct,
      price_ratio: priceRatio,
    };

    setIsLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await response.json();
      if (!response.ok) {
        throw new Error(body?.error?.message || "The prediction request was rejected.");
      }
      setPrediction(body);
    } catch (requestError) {
      setError(requestError.message || "Could not reach the prediction service.");
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#home" aria-label="MessMate AI home">
          <LogoMark />
          <span>
            <strong>messmate</strong>
            <small>DEMAND INTELLIGENCE</small>
          </span>
        </a>
        <div className="topbar-right">
          <span className="service-status">
            <span className={`status-dot ${options ? "is-ready" : ""}`} />
            {options ? "LOCAL MODEL CONNECTED" : "CONNECTING TO MODEL"}
          </span>
          <a className="source-link" href="#about">
            About this model <ArrowUpRight />
          </a>
        </div>
      </header>

      <main id="home">
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow"><span /> FOOD-SERVICE FORECASTING</div>
            <h1>Make room for<br /><em>what’s next.</em></h1>
            <p className="hero-intro">
              A thoughtful estimate of weekly meal demand, shaped by the menu,
              the centre and the choices made before service.
            </p>
            <div className="hero-note">
              <span className="note-icon">↗</span>
              <span>One meal · One fulfilment centre · One week</span>
            </div>
          </div>
          <div className="hero-art" aria-label="Abstract lagoon-green food demand illustration">
            <div className="art-orbit orbit-one" />
            <div className="art-orbit orbit-two" />
            <div className="art-disc">
              <div className="disc-center">
                <span>WEEKLY</span>
                <strong>DEMAND</strong>
                <i />
              </div>
            </div>
            <div className="art-caption">FORECASTING, WITH CONTEXT</div>
            <span className="art-index">01 / 03</span>
          </div>
        </section>

        <section className="workspace" aria-label="Demand forecasting workspace">
          <div className="section-heading">
            <div>
              <div className="eyebrow section-eyebrow">THE FORECAST STUDIO</div>
              <h2>Shape a demand estimate</h2>
            </div>
            <p>Set the service context. The model handles the rest.</p>
          </div>

          <div className="studio-grid">
            <form className="forecast-card" onSubmit={handleSubmit}>
              <div className="card-heading">
                <div className="step-number">01</div>
                <div>
                  <h3>Service inputs</h3>
                  <p>Choose a week, menu item and operating context.</p>
                </div>
              </div>

              {optionsError && <div className="notice notice-error" role="alert">{optionsError}</div>}

              <div className="form-grid">
                <label className="field">
                  <span>Forecast week <b>*</b></span>
                  <input
                    name="week"
                    type="number"
                    min={options?.week.min ?? 1}
                    max={options?.week.max ?? 155}
                    step="1"
                    value={form.week}
                    onChange={updateField}
                    placeholder="e.g. 146"
                    required
                    disabled={!options}
                  />
                  <small>Available weeks: {options?.week.min ?? "—"}–{options?.week.max ?? "—"}</small>
                </label>

                <label className="field">
                  <span>Fulfilment centre <b>*</b></span>
                  <select name="center_id" value={form.center_id} onChange={updateField} required disabled={!options}>
                    <option value="">Select a centre</option>
                    {options?.centers.map((center) => (
                      <option key={center.center_id} value={center.center_id}>
                        Centre {center.center_id} · {center.center_type}
                      </option>
                    ))}
                  </select>
                  <small>Centre details are matched from the dataset.</small>
                </label>

                <label className="field field-wide">
                  <span>Meal <b>*</b></span>
                  <select name="meal_id" value={form.meal_id} onChange={updateField} required disabled={!options}>
                    <option value="">Select a meal</option>
                    {options?.meals.map((meal) => (
                      <option key={meal.meal_id} value={meal.meal_id}>
                        {meal.category} · {meal.cuisine} · #{meal.meal_id}
                      </option>
                    ))}
                  </select>
                  <small>Category and cuisine are taken from the verified meal metadata.</small>
                </label>

                <label className="field">
                  <span>Checkout price · dataset units <b>*</b></span>
                  <div className="input-with-prefix">
                    <input
                      name="checkout_price"
                      type="number"
                      min={options?.price_bounds.checkout_price.min}
                      max={options?.price_bounds.checkout_price.max}
                      step="0.01"
                      value={form.checkout_price}
                      onChange={updateField}
                      placeholder="0.00"
                      required
                      disabled={!options}
                    />
                  </div>
                  <small>Observed range: {options?.price_bounds.checkout_price.min.toFixed(2) ?? "—"}–{options?.price_bounds.checkout_price.max.toFixed(2) ?? "—"}</small>
                </label>

                <label className="field">
                  <span>Base price · dataset units <b>*</b></span>
                  <div className="input-with-prefix">
                    <input
                      name="base_price"
                      type="number"
                      min={options?.price_bounds.base_price.min}
                      max={options?.price_bounds.base_price.max}
                      step="0.01"
                      value={form.base_price}
                      onChange={updateField}
                      placeholder="0.00"
                      required
                      disabled={!options}
                    />
                  </div>
                  <small>Reference price before checkout adjustments.</small>
                </label>

                <label className="field">
                  <span>Email promotion</span>
                  <select name="emailer_for_promotion" value={form.emailer_for_promotion} onChange={updateField} disabled={!options}>
                    <option value="0">No email promotion</option>
                    <option value="1">Email promotion sent</option>
                  </select>
                </label>

                <label className="field">
                  <span>Homepage feature</span>
                  <select name="homepage_featured" value={form.homepage_featured} onChange={updateField} disabled={!options}>
                    <option value="0">Not featured on homepage</option>
                    <option value="1">Featured on homepage</option>
                  </select>
                </label>
              </div>

              {selectedCenter && selectedMeal && (
                <div className="context-strip">
                  <span><i /> {selectedCenter.city_code} · region {selectedCenter.region_code} · {selectedCenter.op_area} op. area</span>
                  <span>{selectedMeal.cuisine} cuisine</span>
                </div>
              )}

              {validPrices && (
                <details className="derived-details">
                  <summary>Model-derived price features</summary>
                  <div>
                    <span>Discount ratio <b>{priceDiscountPct.toFixed(4)}</b></span>
                    <span>Checkout / base ratio <b>{priceRatio.toFixed(4)}</b></span>
                  </div>
                </details>
              )}

              {weekBeyondTraining && (
                <div className="notice notice-warning" role="status">
                  Week {form.week} is beyond the model’s training period (weeks 1–116). The estimate is an extrapolation; interpret it cautiously.
                </div>
              )}

              {error && <div className="notice notice-error" role="alert">{error}</div>}

              <button className="predict-button" type="submit" disabled={!options || isLoading}>
                {isLoading ? (
                  <><span className="spinner" /> Estimating demand…</>
                ) : (
                  <>Generate estimate <span aria-hidden="true">→</span></>
                )}
              </button>
              <p className="form-footnote">The estimate reflects the saved regression model—not a stock or order recommendation.</p>
            </form>

            <aside className="result-column">
              <div className={`result-card ${prediction ? "has-result" : ""}`} aria-live="polite">
                <div className="result-topline">
                  <span className="result-label">MODEL ESTIMATE</span>
                  <span className="result-spark" aria-hidden="true">✳</span>
                </div>
                {prediction ? (
                  <>
                    <div className="result-value">{prediction.prediction.num_orders}</div>
                    <div className="result-unit">estimated orders</div>
                    <div className="result-divider" />
                    <p className="result-caption">
                      Weekly demand estimate for {selectedMeal?.category || "the selected meal"} at
                      {" "}centre {form.center_id}, week {form.week}.
                    </p>
                    <div className="result-model">
                      <span className="mini-model-mark">M</span>
                      <span><b>{prediction.model}</b><small>Regression · target: {prediction.target}</small></span>
                    </div>
                  </>
                ) : (
                  <div className="empty-result">
                    <div className="empty-glyph" aria-hidden="true">
                      <span /><span /><span /><span /><span />
                    </div>
                    <h3>Your estimate<br />will appear here.</h3>
                    <p>Complete the service inputs to get a model-generated demand estimate.</p>
                  </div>
                )}
              </div>
              <div className="model-note">
                <span className="note-mark">i</span>
                <p>No probability or confidence score is shown: this is a regression forecast.</p>
              </div>
            </aside>
          </div>
        </section>

        <section className="model-strip" id="about">
          <div className="strip-intro">
            <div className="eyebrow section-eyebrow">UNDER THE SURFACE</div>
            <h2>Grounded in the<br />data, not guesswork.</h2>
            <p>MessMate uses a saved machine-learning pipeline and the dataset’s own meal and centre context.</p>
          </div>
          <div className="model-facts">
            <div className="fact">
              <span className="fact-number">361,348</span>
              <span className="fact-label">model-fit observations · weeks 1–116</span>
            </div>
            <div className="fact">
              <span className="fact-number">77 <i>/</i> 51</span>
              <span className="fact-label">centres <i>·</i> meals</span>
            </div>
            <div className="fact">
              <span className="fact-number">Extra Trees</span>
              <span className="fact-label">saved regression pipeline</span>
            </div>
            <div className="fact fact-note">
              <span className="fact-label">EVALUATION CONTEXT</span>
              <span>RMSE 187.64 on the untouched internal test period (weeks 131–145), as recorded in the executed notebook.</span>
            </div>
          </div>
        </section>

        <footer className="footer">
          <a className="footer-brand" href="#home"><LogoMark /><span>messmate</span></a>
          <span>Food-service fulfilment-centre data · Not university-specific</span>
          <span>LOCAL PROJECT · MODEL V1</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
