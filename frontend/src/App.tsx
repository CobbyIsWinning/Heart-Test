import { FormEvent, useEffect, useMemo, useState } from "react";
import heroImage from "./assets/heart-health-hero.png";

type Field = {
  name: string;
  label: string;
  help: string;
  default: number;
  step?: number;
  unit?: string;
  options?: Array<{
    value: number;
    label: string;
  }>;
};

type PatientValues = Record<string, number | string>;

type FieldsResponse = {
  fields: Field[];
  sample: PatientValues;
};

type PredictionResult = {
  naive_bayes_prediction: string;
  logistic_regression_prediction: string;
  logistic_regression_probability: number;
  final_prediction: string;
  response: string;
};

type Screen = "landing" | "test" | "result";

const TEST_STEPS = [
  {
    title: "Patient Basics",
    eyebrow: "Step 1",
    description: "Start with the patient's age and recorded sex.",
    fields: ["age", "sex"],
  },
  {
    title: "Symptoms",
    eyebrow: "Step 2",
    description: "Capture chest pain, exercise angina, and ST segment symptoms.",
    fields: ["cp", "exang", "oldpeak", "slope"],
  },
  {
    title: "Vitals and Labs",
    eyebrow: "Step 3",
    description: "Enter measured clinical values from the visit.",
    fields: ["trestbps", "chol", "fbs", "thalach"],
  },
  {
    title: "Heart Tests",
    eyebrow: "Step 4",
    description: "Finish with ECG, fluoroscopy, and thalassemia findings.",
    fields: ["restecg", "ca", "thal"],
  },
];

const HEART_TOPICS = [
  {
    title: "Coronary Artery Disease",
    text: "Plaque can narrow the arteries that supply the heart, raising the risk of chest pain and heart attack.",
  },
  {
    title: "Arrhythmias",
    text: "Irregular heart rhythms can affect how efficiently blood moves through the body.",
  },
  {
    title: "Heart Failure",
    text: "A weakened heart may struggle to pump enough blood for normal activity and organ function.",
  },
];

function getResultExplanation(result: PredictionResult, probability: number) {
  const modelsAgree = result.naive_bayes_prediction === result.logistic_regression_prediction;
  const probabilityBand =
    probability >= 70 ? "high" : probability >= 40 ? "moderate" : "low";
  const finalIsPositive = result.final_prediction === "Heart Disease";

  return {
    modelsAgree,
    probabilityBand,
    summary: finalIsPositive
      ? "The final result indicates heart disease because the input pattern is closer to patients in the training data who had heart disease."
      : "The final result indicates no heart disease because the input pattern is closer to patients in the training data without heart disease.",
    probabilityText: `The Logistic Regression model estimated a ${probabilityBand} probability of heart disease at ${probability.toFixed(
      1,
    )}%.`,
    agreementText: modelsAgree
      ? "Both models reached the same prediction, which makes the output more consistent."
      : "The two models disagreed, so the app uses the Logistic Regression result as the final decision because it also provides a probability.",
  };
}

function App() {
  const [fields, setFields] = useState<Field[]>([]);
  const [values, setValues] = useState<PatientValues>({});
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [screen, setScreen] = useState<Screen>("landing");
  const [currentStep, setCurrentStep] = useState(0);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch("/api/fields")
      .then((response) => response.json() as Promise<FieldsResponse>)
      .then((data) => {
        setFields(data.fields);
        setValues(data.sample);
      })
      .catch(() => setError("Could not load the predictor fields."));
  }, []);

  const isReady = fields.length > 0;
  const fieldsByName = useMemo(() => new Map(fields.map((field) => [field.name, field])), [fields]);
  const step = TEST_STEPS[currentStep];
  const isFirstStep = currentStep === 0;
  const isLastStep = currentStep === TEST_STEPS.length - 1;
  const progress = ((currentStep + 1) / TEST_STEPS.length) * 100;
  const probability = result ? result.logistic_regression_probability * 100 : 0;
  const explanation = result ? getResultExplanation(result, probability) : null;

  function startTest() {
    setScreen("test");
    setCurrentStep(0);
    setResult(null);
    setError("");
  }

  function updateValue(name: string, value: string) {
    setValues((current) => ({ ...current, [name]: value }));
  }

  function useSample() {
    const sample: PatientValues = {};
    fields.forEach((field) => {
      sample[field.name] = field.default;
    });
    setValues(sample);
    setResult(null);
    setError("");
  }

  function goNext() {
    setError("");
    setCurrentStep((current) => Math.min(current + 1, TEST_STEPS.length - 1));
  }

  function goBack() {
    setError("");
    setCurrentStep((current) => Math.max(current - 1, 0));
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    const patient: PatientValues = {};
    fields.forEach((field) => {
      patient[field.name] = Number(values[field.name]);
    });

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ patient }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Prediction failed.");
      }
      setResult(data as PredictionResult);
      setScreen("result");
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Prediction failed.");
    } finally {
      setLoading(false);
    }
  }

  function renderField(field: Field) {
    return (
      <div
        className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm transition focus-within:border-clinical focus-within:ring-2 focus-within:ring-clinical/15"
        key={field.name}
      >
        <label className="mb-1.5 block text-sm font-bold text-ink" htmlFor={field.name}>
          {field.label}
        </label>
        <span className="mb-3 block min-h-[18px] text-sm leading-5 text-slate-500">{field.help}</span>
        {field.options ? (
          <select
            className="min-h-12 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm font-semibold text-ink outline-none"
            id={field.name}
            value={values[field.name] ?? ""}
            onChange={(event) => updateValue(field.name, event.target.value)}
            required
          >
            {field.options.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        ) : (
          <div className="flex min-h-12 overflow-hidden rounded-md border border-slate-300 bg-white">
            <input
              className="min-w-0 flex-1 bg-transparent px-3 py-2 text-sm font-semibold text-ink outline-none"
              id={field.name}
              type="number"
              step={field.step}
              placeholder={String(field.default)}
              value={values[field.name] ?? ""}
              onChange={(event) => updateValue(field.name, event.target.value)}
              required
            />
            {field.unit && (
              <span className="flex items-center border-l border-slate-200 bg-slate-100 px-3 text-xs font-bold text-slate-600">
                {field.unit}
              </span>
            )}
          </div>
        )}
      </div>
    );
  }

  if (screen === "landing") {
    return (
      <main className="min-h-screen bg-[#f7f9fb] text-ink antialiased">
        <section className="relative min-h-[92vh] overflow-hidden">
          <img
            alt="Heart health screening dashboard"
            className="absolute inset-0 h-full w-full object-cover"
            src={heroImage}
          />
          <div className="absolute inset-0 bg-gradient-to-r from-white via-white/88 to-white/20" />
          <div className="relative flex min-h-[92vh] max-w-7xl flex-col justify-center px-5 py-12 sm:px-8 lg:px-10">
            <div className="max-w-2xl">
              <span className="inline-flex rounded-full bg-clinical/10 px-4 py-2 text-xs font-extrabold uppercase tracking-wide text-clinical">
                Heart disease predictor
              </span>
              <h1 className="mt-5 text-[40px] font-black leading-[1.05] text-ink sm:text-[58px] lg:text-[68px]">
                Learn about heart risk, then take a quick test.
              </h1>
              <p className="mt-5 max-w-xl text-lg leading-8 text-slate-700">
                Heart related diseases can affect blood flow, rhythm, and the heart muscle itself.
                This tool uses a trained machine learning model to estimate risk from common
                clinical inputs.
              </p>
              <div className="mt-8 flex flex-wrap gap-3">
                <button
                  className="min-h-12 rounded-md bg-clinical px-6 py-3 text-base font-extrabold text-white shadow-lg shadow-clinical/20 transition hover:bg-[#185f5f] disabled:cursor-not-allowed disabled:opacity-60"
                  disabled={!isReady}
                  onClick={startTest}
                  type="button"
                >
                  Take a test
                </button>
                <button
                  className="min-h-12 rounded-md border border-slate-300 bg-white/90 px-6 py-3 text-base font-extrabold text-ink shadow-sm transition hover:bg-white disabled:cursor-not-allowed disabled:opacity-60"
                  disabled={!isReady}
                  onClick={() => {
                    useSample();
                    startTest();
                  }}
                  type="button"
                >
                  Try sample values
                </button>
              </div>
            </div>
          </div>
        </section>

        <section className="px-5 py-12 sm:px-8 lg:px-10">
          <div className="mx-auto max-w-7xl">
            <div className="mb-6 flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
              <div>
                <p className="text-sm font-extrabold uppercase text-clinical">About heart diseases</p>
                <h2 className="mt-2 text-3xl font-black">Common conditions the heart can face</h2>
              </div>
              <p className="max-w-2xl leading-7 text-slate-600">
                Early screening can help identify patterns that deserve medical attention. This app
                explains a model estimate, not a diagnosis.
              </p>
            </div>
            <div className="grid gap-4 md:grid-cols-3">
              {HEART_TOPICS.map((topic) => (
                <article className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm" key={topic.title}>
                  <h3 className="text-lg font-black">{topic.title}</h3>
                  <p className="mt-3 leading-7 text-slate-600">{topic.text}</p>
                </article>
              ))}
            </div>
          </div>
        </section>
      </main>
    );
  }

  if (screen === "result" && result && explanation) {
    return (
      <main className="min-h-screen bg-[#f7f9fb] px-5 py-8 text-ink antialiased sm:px-8 lg:px-10">
        <section className="mx-auto max-w-5xl">
          <button
            className="mb-6 rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-bold text-ink shadow-sm hover:bg-slate-50"
            onClick={() => setScreen("landing")}
            type="button"
          >
            Back to home
          </button>

          <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm sm:p-8">
            <p className="text-sm font-extrabold uppercase text-clinical">Final results</p>
            <div className="mt-4 grid gap-6 lg:grid-cols-[1fr_320px] lg:items-start">
              <div>
                <h1 className="text-[36px] font-black leading-tight sm:text-[52px]">
                  {result.final_prediction}
                </h1>
                <p className="mt-4 text-lg leading-8 text-slate-700">{result.response}</p>
              </div>
              <div className="rounded-lg bg-ink p-5 text-white">
                <p className="text-sm font-bold text-slate-300">Logistic probability</p>
                <strong className="mt-2 block text-4xl">{probability.toFixed(2)}%</strong>
                <div className="mt-4 h-3 overflow-hidden rounded-full bg-white/15">
                  <div
                    className="h-full rounded-full bg-emerald-300"
                    style={{ width: `${Math.min(Math.max(probability, 0), 100)}%` }}
                  />
                </div>
              </div>
            </div>

            <div className="mt-8 grid gap-4 md:grid-cols-2">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
                <p className="text-sm font-bold uppercase text-slate-500">Naive Bayes</p>
                <strong className="mt-2 block text-xl">{result.naive_bayes_prediction}</strong>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
                <p className="text-sm font-bold uppercase text-slate-500">Logistic Regression</p>
                <strong className="mt-2 block text-xl">{result.logistic_regression_prediction}</strong>
              </div>
            </div>

            <section className="mt-8 rounded-lg border border-emerald-200 bg-emerald-50 p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-xl font-black">Why this result?</h2>
                <span className="rounded-full bg-emerald-100 px-3 py-1 text-xs font-extrabold uppercase text-emerald-800">
                  {explanation.modelsAgree ? "Models agree" : "Models differ"}
                </span>
              </div>
              <div className="mt-4 space-y-3 leading-7 text-slate-700">
                <p>{explanation.summary}</p>
                <p>{explanation.probabilityText}</p>
                <p>{explanation.agreementText}</p>
              </div>
              <p className="mt-5 rounded-md border border-emerald-200 bg-white p-3 text-sm leading-6 text-slate-600">
                This is a machine learning estimate based on the Cleveland heart disease dataset.
                It should not replace a clinician's diagnosis.
              </p>
            </section>

            <div className="mt-8 flex flex-wrap gap-3">
              <button
                className="min-h-12 rounded-md bg-clinical px-5 py-3 font-extrabold text-white hover:bg-[#185f5f]"
                onClick={startTest}
                type="button"
              >
                Take another test
              </button>
              <button
                className="min-h-12 rounded-md border border-slate-300 bg-white px-5 py-3 font-extrabold text-ink hover:bg-slate-50"
                onClick={() => setScreen("landing")}
                type="button"
              >
                Return home
              </button>
            </div>
          </div>
        </section>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-[#f7f9fb] text-ink antialiased">
      <section className="mx-auto grid min-h-screen max-w-7xl gap-8 px-5 py-8 sm:px-8 lg:grid-cols-[300px_1fr] lg:px-10">
        <aside className="lg:pt-4">
          <button
            className="mb-6 rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-bold shadow-sm hover:bg-slate-50"
            onClick={() => setScreen("landing")}
            type="button"
          >
            Back to home
          </button>
          <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-sm font-extrabold uppercase text-clinical">Heart risk test</p>
            <h1 className="mt-2 text-3xl font-black leading-tight">Complete each step</h1>
            <div className="mt-5 h-3 overflow-hidden rounded-full bg-slate-100">
              <div className="h-full rounded-full bg-clinical" style={{ width: `${progress}%` }} />
            </div>
            <p className="mt-3 text-sm font-bold text-slate-500">
              Step {currentStep + 1} of {TEST_STEPS.length}
            </p>
            <div className="mt-5 space-y-2">
              {TEST_STEPS.map((item, index) => (
                <button
                  className={`w-full rounded-md border px-3 py-3 text-left text-sm font-bold transition ${
                    index === currentStep
                      ? "border-clinical bg-clinical text-white"
                      : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-white"
                  }`}
                  key={item.title}
                  onClick={() => setCurrentStep(index)}
                  type="button"
                >
                  {item.title}
                </button>
              ))}
            </div>
          </div>
        </aside>

        <form className="flex flex-col justify-center" onSubmit={submit}>
          <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm sm:p-8">
            <p className="text-sm font-extrabold uppercase text-clinical">{step.eyebrow}</p>
            <h2 className="mt-2 text-[34px] font-black leading-tight sm:text-[46px]">{step.title}</h2>
            <p className="mt-3 max-w-2xl text-lg leading-8 text-slate-600">{step.description}</p>

            <div className="mt-7 grid grid-cols-1 gap-4 sm:grid-cols-2">
              {step.fields.map((fieldName) => {
                const field = fieldsByName.get(fieldName);
                return field ? renderField(field) : null;
              })}
            </div>

            {error && (
              <div className="mt-5 rounded-lg border border-red-200 bg-red-50 p-3 text-sm font-bold text-red-700">
                {error}
              </div>
            )}

            <div className="mt-8 flex flex-wrap justify-between gap-3 border-t border-slate-200 pt-5">
              <button
                className="min-h-12 rounded-md border border-slate-300 bg-white px-5 py-3 font-extrabold text-ink hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
                disabled={isFirstStep}
                onClick={goBack}
                type="button"
              >
                Previous
              </button>
              <div className="flex flex-wrap gap-3">
                <button
                  className="min-h-12 rounded-md border border-slate-300 bg-white px-5 py-3 font-extrabold text-ink hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
                  disabled={!isReady}
                  onClick={useSample}
                  type="button"
                >
                  Use sample values
                </button>
                {isLastStep ? (
                  <button
                    className="min-h-12 rounded-md bg-clinical px-5 py-3 font-extrabold text-white shadow-sm hover:bg-[#185f5f] disabled:cursor-wait disabled:opacity-60"
                    disabled={!isReady || loading}
                    type="submit"
                  >
                    {loading ? "Submitting..." : "Submit for final results"}
                  </button>
                ) : (
                  <button
                    className="min-h-12 rounded-md bg-clinical px-5 py-3 font-extrabold text-white shadow-sm hover:bg-[#185f5f]"
                    onClick={goNext}
                    type="button"
                  >
                    Continue
                  </button>
                )}
              </div>
            </div>
          </div>
        </form>
      </section>
    </main>
  );
}

export default App;
