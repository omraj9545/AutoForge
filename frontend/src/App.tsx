import {initialRenewal, RenewalFields} from "./Renewal";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  CheckCircle2,
  ChevronRight,
  CircleHelp,
  Cloud,
  Database,
  ExternalLink,
  FileSpreadsheet,
  FlaskConical,
  LayoutDashboard,
  Loader2,
  Menu,
  Monitor,
  Plus,
  Search,
  ShieldCheck,
  Trash2,
  Upload,
  X,
  Zap,
} from "lucide-react";
import type { ReactNode } from "react";
import { API, date, modelName, number, post, request, statusName } from "./api";
import type { Dataset, Experiment, Health } from "./types";
import ExperimentView from "./ExperimentView";
import RunComparison from "./RunComparison";

type Page = "overview" | "datasets" | "experiments";
type Toast = { message: string; error?: boolean };

export function Status({ value }: { value: string }) {
  return (
    <span className={`status status-${value}`}>
      <i />
      {statusName(value)}
    </span>
  );
}
export function Empty({
  icon,
  title,
  text,
  action,
}: {
  icon: ReactNode;
  title: string;
  text: string;
  action?: ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty-icon">{icon}</div>
      <h3>{title}</h3>
      <p>{text}</p>
      {action}
    </div>
  );
}
export function Modal({
  title,
  subtitle,
  children,
  close,
  wide = false,
}: {
  title: string;
  subtitle?: string;
  children: ReactNode;
  close: () => void;
  wide?: boolean;
}) {
  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    document.addEventListener("keydown", handler);
    const old = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", handler);
      document.body.style.overflow = old;
    };
  }, [close]);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const element = ref.current;
    element?.querySelector<HTMLElement>("button, input, select")?.focus();
    const trap = (event: KeyboardEvent) => {
      if (event.key !== "Tab" || !element) return;
      const items = [
        ...element.querySelectorAll<HTMLElement>(
          "button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href]",
        ),
      ];
      const first = items[0],
        last = items[items.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last?.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first?.focus();
      }
    };
    element?.addEventListener("keydown", trap);
    return () => {
      element?.removeEventListener("keydown", trap);
      previous?.focus();
    };
  }, []);
  return (
    <div
      className="modal-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) close();
      }}
    >
      <div
        ref={ref}
        className={`modal ${wide ? "modal-wide" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-label={title}
      >
        <div className="modal-header">
          <div>
            <h2>{title}</h2>
            {subtitle && <p>{subtitle}</p>}
          </div>
          <button
            className="icon-button"
            onClick={close}
            aria-label="Close dialog"
          >
            <X size={20} />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState<Page>("overview");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [mode,setMode] = useState<"general"|"retention">(() => localStorage.getItem("autoforge.mode")==="retention"?"retention":"general");
  const [allExperiments, setExperiments] = useState<Experiment[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [toast, setToast] = useState<Toast | null>(null);
  const [create, setCreate] = useState(false);
  const [initialDataset, setInitialDataset] = useState("");
  const [retrySeed, setRetrySeed] = useState<Experiment | null>(null);
  const [inspect, setInspect] = useState<Dataset | null>(null);
  const [uploading, setUploading] = useState(false);
  const [search, setSearch] = useState("");
  const [mobileMenu, setMobileMenu] = useState(false);
  const [guide, setGuide] = useState(false);
  const menuButton = useRef<HTMLButtonElement>(null);
  const sidebar = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!mobileMenu) return;
    const items = sidebar.current?.querySelectorAll<HTMLElement>("a[href], button, select");
    if (!items?.length) return;
    const first = items[0], last = items[items.length - 1];
    first.focus();
    function handleKey(event: KeyboardEvent) {
      if (event.key === "Escape") setMobileMenu(false);
      if (event.key !== "Tab") return;
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("keydown", handleKey);
      menuButton.current?.focus();
    };
  }, [mobileMenu]);
  const uploadRef = useRef<HTMLInputElement>(null);
  const refresh = useCallback(async () => {
    try {
      const [ds, runs, info] = await Promise.all([
        request<Dataset[]>("/datasets"),
        request<Experiment[]>("/experiments"),
        request<Health>("/health"),
      ]);
      setDatasets(ds);
      setExperiments(runs);
      setHealth(info);
      setError("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);
  useEffect(() => {
    void refresh();
    const interval = setInterval(() => void refresh(), 2500);
    return () => clearInterval(interval);
  }, [refresh]);
  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(null), 6000);
    return () => clearTimeout(timer);
  }, [toast]);
  useEffect(() => {
    const readRoute = () => {
      const [section, id] = window.location.hash.slice(1).split("/");
      if (["overview", "datasets", "experiments"].includes(section))
        setPage(section as Page);
      setSelectedId(section === "experiments" && id ? id : null);
      setSearch("");
    };
    readRoute();
    window.addEventListener("hashchange", readRoute);
    return () => window.removeEventListener("hashchange", readRoute);
  }, []);
  function navigate(section: Page, id?: string) {
    window.location.hash = section + (id ? "/" + id : "");
    setPage(section);
    setSelectedId(id || null);
    setSearch("");
    setMobileMenu(false);
  }
  function newExperiment(dataset?: string) {
    setRetrySeed(null);
    setInitialDataset(dataset || datasets[0]?.id || "");
    setCreate(true);
  }
  async function upload(file: File) {
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const dataset = await request<Dataset>("/datasets", {
        method: "POST",
        body: form,
      });
      await refresh();
      navigate("datasets");
      setCreate(false);
      setInspect(dataset);
      setToast({ message: `${dataset.name} is ready to explore.` });
    } catch (e) {
      setToast({ message: (e as Error).message, error: true });
    } finally {
      setUploading(false);
      if (uploadRef.current) uploadRef.current.value = "";
    }
  }
  async function loadSample(name: string) {
    try {
      const response = await fetch(`${API}/samples/${name}`);
      if (!response.ok) throw new Error("Sample dataset is unavailable.");
      await upload(
        new File([await response.blob()], name, { type: "text/csv" }),
      );
    } catch (e) {
      setToast({ message: (e as Error).message, error: true });
    }
  }
  async function remove(dataset: Dataset) {
    try {
      await request(`/datasets/${dataset.id}`, { method: "DELETE" });
      setInspect(null);
      await refresh();
      setToast({ message: "Dataset deleted." });
    } catch (e) {
      setToast({ message: (e as Error).message, error: true });
    }
  }
  const experiments = mode==="retention" ? allExperiments.filter(run=>run.config.retention) : allExperiments;
  const completed = experiments.filter((e) => e.status === "completed");
  const filteredRuns = experiments.filter((e) =>
    `${e.name} ${datasets.find((d) => d.id === e.dataset_id)?.name} ${e.config.task} ${e.config.execution}`
      .toLowerCase()
      .includes(search.toLowerCase()),
  );
  const filteredDatasets = datasets.filter((d) =>
    d.name.toLowerCase().includes(search.toLowerCase()),
  );

  return (
    <div className="app-shell">
      <input
        ref={uploadRef}
        type="file"
        accept=".csv,text/csv"
        hidden
        aria-label="Upload CSV file"
        onChange={(e) => {
          if (e.target.files?.[0]) void upload(e.target.files[0]);
        }}
      />
      {mobileMenu && (
        <div className="sidebar-scrim" onClick={() => setMobileMenu(false)} />
      )}
      <aside id="navigation" ref={sidebar} aria-label="Navigation" className={`sidebar ${mobileMenu ? "is-open" : ""}`}>
        <a
          className="brand"
          href="#overview"
          onClick={() => navigate("overview")}
        >
          <span>Auto<span className="brand-accent">Forge</span></span>
        </a>
        <label className="mode-switch">Mode
          <select value={mode} onChange={event=>{
            const next = event.target.value === "retention" ? "retention" : "general";
            localStorage.setItem("autoforge.mode", next); setMode(next); navigate("overview");
          }}><option value="general">General</option><option value="retention">Retention</option></select>
        </label>
        <nav>
          {(
            [
              { id: "overview", label: "Overview", icon: LayoutDashboard },
              { id: "datasets", label: "Datasets", icon: Database },
              { id: "experiments", label: "Experiments", icon: FlaskConical },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              aria-current={page === item.id ? "page" : undefined}
              className={`nav-item ${page === item.id ? "active" : ""}`}
              onClick={() => navigate(item.id)}
            >
              <item.icon size={19} />
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <button className="nav-item" onClick={() => { setMobileMenu(false); setGuide(true); }}>
          <BookOpen size={19} />
          <span>Guide</span>
        </button>
        <a className="nav-item" href="/docs" target="_blank" rel="noreferrer">
          <Activity size={19} />
          <span>API docs</span>
          <ArrowUpRight size={14} />
        </a>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <div className="breadcrumbs">
            <button
              className="icon-button mobile-only"
              ref={menuButton}
              aria-expanded={mobileMenu}
              aria-controls="navigation"
              aria-label="Open navigation"
              onClick={() => setMobileMenu(true)}
            >
              <Menu size={21} />
            </button>
            <span>AutoForge</span>
            <ChevronRight size={14} />
            <strong>{page.charAt(0).toUpperCase() + page.slice(1)}</strong>
            {selectedId && (
              <>
                <ChevronRight size={14} />
                <span>Experiment</span>
              </>
            )}
          </div>
          <div className="topbar-right">
            <span
              className={`environment ${health?.worker.available ? "" : "offline"}`}
            >
              <i />
              {health?.worker.available
                ? "Local worker online"
                : "Worker offline"}
            </span>
            <button
              className="icon-button"
              aria-label="Open help"
              onClick={() => setGuide(true)}
            >
              <CircleHelp size={19} />
            </button>
          </div>
        </header>
        <main>
          {error && (
            <div className="alert error">
              <Activity size={18} />
              <span>{error}</span>
              <button onClick={() => void refresh()}>Retry connection</button>
            </div>
          )}
          {selectedId ? (
            <ExperimentView
              key={selectedId}
              id={selectedId}
              datasets={datasets}
              refresh={refresh}
              notify={setToast}
              back={() => navigate("experiments")}
              retry={(experiment) => {
                setRetrySeed(experiment);
                setInitialDataset(experiment.dataset_id);
                setCreate(true);
              }}
            />
          ) : (
            <>
              <div className="page-heading">
                <div>
                  <h1>{page === "overview" ? "Overview" : page === "datasets" ? "Datasets" : "Experiments"}</h1>
                </div>
                <button
                  className="button primary"
                  onClick={() => newExperiment()}
                >
                  <Plus size={17} />
                  New experiment
                </button>
              </div>
              {page === "overview" && (
                <>
                  <section className="panel overview-import">
                    <div>
                      <h2>{mode==="retention"?"Renewal history":"Import a dataset"}</h2>
                      <p>{mode==="retention"?"Train on dated renewal outcomes, backtest your shortlist, then score upcoming accounts.":"Upload a CSV to inspect its columns and configure a training run."}</p>
                    </div>
                    {mode==="retention" && <button className="button secondary" disabled={uploading} onClick={()=>void loadSample("renewal-history.csv")}>Load renewal sample</button>}
                    <button className="button primary" onClick={() => uploadRef.current?.click()} disabled={uploading}>
                      <Upload size={16} />{uploading ? "Uploading…" : "Upload CSV"}
                    </button>
                  </section>
                </>
              )}
              {page === "datasets" ? (
                <>
                  <div className="list-toolbar">
                    <div className="search-field">
                      <Search size={17} />
                      <input
                        aria-label="Search datasets"
                        placeholder="Search datasets…"
                        value={search}
                        onChange={(e) => setSearch(e.target.value)}
                      />
                    </div>
                    <button
                      className="button primary"
                      onClick={() => uploadRef.current?.click()}
                      disabled={uploading}
                    >
                      <Upload size={16} />
                      {uploading ? "Uploading…" : "Upload CSV"}
                    </button>
                  </div>
                  <section className="panel">
                    {!datasets.length ? (
                      <Empty
                        icon={<Database size={28} />}
                        title="No datasets yet"
                        text="Upload a CSV with numeric or categorical features to create a dataset."
                        action={
                          <button
                            className="button primary"
                            onClick={() => uploadRef.current?.click()}
                          >
                            <Upload size={16} />
                            Upload CSV
                          </button>
                        }
                      />
                    ) : (
                      <div className="table-scroll">
                        <table>
                          <thead>
                            <tr>
                              <th>Dataset</th>
                              <th>Rows</th>
                              <th>Features</th>
                              <th>Missing cells</th>
                              <th>Added</th>
                              <th />
                            </tr>
                          </thead>
                          <tbody>
                            {filteredDatasets.map((dataset) => (
                              <tr key={dataset.id}>
                                <td>
                                  <button
                                    className="table-name"
                                    onClick={() => setInspect(dataset)}
                                  >
                                    <span className="file-icon">
                                      <FileSpreadsheet size={19} />
                                    </span>
                                    <span>
                                      <strong>{dataset.name}</strong>
                                      <small>CSV dataset</small>
                                    </span>
                                  </button>
                                </td>
                                <td>{number(dataset.profile.rows, 0)}</td>
                                <td>{dataset.profile.columns.length}</td>
                                <td>{number(dataset.profile.missing, 0)}</td>
                                <td>{date(dataset.created_at)}</td>
                                <td>
                                  <button
                                    className="button small secondary"
                                    onClick={() => newExperiment(dataset.id)}
                                  >
                                    Train
                                    <ArrowRight size={13} />
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                        {!filteredDatasets.length && (
                          <p className="no-matches">
                            No datasets match your search.
                          </p>
                        )}
                      </div>
                    )}
                  </section>
                  {mode==="retention" ? <button className="button secondary" disabled={uploading} onClick={()=>void loadSample("renewal-history.csv")}>Load renewal history sample</button> : <SampleCards load={loadSample} disabled={uploading} />}
                </>
              ) : (
                <>
                  <div className="section-heading">
                    <div>
                      <h2>
                        {page === "overview"
                          ? "Recent experiments"
                          : "All experiments"}
                        <span className="count-pill">{experiments.length}</span>
                      </h2>

                    </div>
                    {page === "overview" ? (
                      <button
                        className="link-button"
                        onClick={() => navigate("experiments")}
                      >
                        View all experiments
                        <ArrowRight size={15} />
                      </button>
                    ) : (
                      <div className="search-field">
                        <Search size={17} />
                        <input
                          aria-label="Search experiments"
                          placeholder="Search experiments…"
                          value={search}
                          onChange={(e) => setSearch(e.target.value)}
                        />
                      </div>
                    )}
                  </div>
                  <section className="panel">
                    {loading ? (
                      <div className="loading">
                        <Loader2 className="spin" />
                        Loading workspace…
                      </div>
                    ) : !experiments.length ? (
                      <Empty
                        icon={<FlaskConical size={26} />}
                        title="No experiments yet"
                        text="Select a dataset and target column to start training."
                        action={
                          <button
                            className="button secondary"
                            onClick={() => newExperiment()}
                          >
                            <Plus size={16} />
                            Create experiment
                          </button>
                        }
                      />
                    ) : (
                      <div className="table-scroll">
                        <table className="run-table">
                          <thead>
                            <tr>
                              <th>Experiment</th>
                              <th>Task</th>
                              <th>Training</th>
                              <th>Status</th>
                              <th>Best model</th>
                              <th />
                            </tr>
                          </thead>
                          <tbody>
                            {(page === "overview"
                              ? experiments.slice(0, 5)
                              : filteredRuns
                            ).map((experiment) => (
                              <tr key={experiment.id}>
                                <td>
                                  <button
                                    className="table-name"
                                    onClick={() =>
                                      navigate("experiments", experiment.id)
                                    }
                                  >
                                    <span>
                                      <strong>{experiment.name}</strong>
                                      <small>
                                        {datasets.find(
                                          (d) => d.id === experiment.dataset_id,
                                        )?.name || "Dataset"}{" "}

                                      </small>
                                    </span>
                                  </button>
                                </td>
                                <td>
                                  <span className="task-label">
                                    {experiment.config.task}
                                  </span>
                                </td>
                                <td>
                                  <span className="location-label">
                                    {experiment.config.execution === "local" ? (
                                      <Monitor size={14} />
                                    ) : (
                                      <Cloud size={14} />
                                    )}
                                    {experiment.config.execution === "local"
                                      ? "Local"
                                      : experiment.config.colab_connection === "api" ? "Colab API" : "Colab MCP"}
                                  </span>
                                </td>
                                <td>
                                  <Status value={experiment.status} />
                                </td>
                                <td>
                                  {experiment.result ? (
                                    modelName(experiment.result.winner.family)
                                  ) : (
                                    <span className="muted">—</span>
                                  )}
                                </td>
                                <td>
                                  <button
                                    className="icon-button"
                                    aria-label={`Open ${experiment.name}`}
                                    onClick={() =>
                                      navigate("experiments", experiment.id)
                                    }
                                  >
                                    <ArrowUpRight size={17} />
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                        {page === "experiments" && !filteredRuns.length && (
                          <p className="no-matches">
                            No experiments match your search.
                          </p>
                        )}
                      </div>
                    )}
                  </section>
                  {page === "experiments" && <RunComparison runs={completed} datasets={datasets} />}
                  {page === "overview" && (
                    <div className="bottom-grid">
                      <div className="training-card">
                        <div className="step-icon blue">
                          <Monitor size={20} />
                        </div>
                        <div>
                          <h3>Training options</h3>
                          <p>
                            Train on this computer or in Google Colab. Track
                            progress and review results here.
                          </p>
                        </div>
                        <button
                          className="icon-button"
                          aria-label="Learn about training options"
                          onClick={() => setGuide(true)}
                        >
                          <ArrowUpRight size={19} />
                        </button>
                      </div>
                      <div className="training-card api-card">
                        <div className="step-icon green">
                          <Activity size={20} />
                        </div>
                        <div>
                          <h3>Prediction API</h3>
                          <p>
                            Every completed model has a local prediction API.
                          </p>
                          <a href="/docs" target="_blank" rel="noreferrer">
                            Explore the API
                            <ArrowUpRight size={13} />
                          </a>
                        </div>
                      </div>
                    </div>
                  )}
                </>
              )}
            </>
          )}
        </main>
      </div>
      {toast && (
        <div
          className={`toast ${toast.error ? "toast-error" : ""}`}
          role="status"
        >
          {toast.error ? <CircleHelp size={19} /> : <CheckCircle2 size={19} />}
          <span>{toast.message}</span>
          <button
            aria-label="Dismiss notification"
            onClick={() => setToast(null)}
          >
            <X size={16} />
          </button>
        </div>
      )}
      {create && (
        <CreateExperiment
          retentionMode={retrySeed ? Boolean(retrySeed.config.retention) : mode==="retention"}
          datasets={datasets}
          initialDataset={initialDataset}
          seed={retrySeed}
          close={() => setCreate(false)}
          upload={() => {
            setCreate(false);
            uploadRef.current?.click();
          }}
          created={async (experiment) => {
            setCreate(false);
            await refresh();
            navigate("experiments", experiment.id);
            setToast({
              message:
                experiment.config.execution === "local"
                  ? "Experiment queued. Your models are up next."
                  : experiment.status === "colab_running"
                    ? experiment.config.colab_connection === "api" ? "Connecting to the Colab API." : "Opening Colab. Keep the new browser tab open."
                    : "Check the Colab experiment for next steps.",
            });
          }}
        />
      )}
      {inspect && (
        <DatasetModal
          dataset={inspect}
          close={() => setInspect(null)}
          train={() => {
            newExperiment(inspect.id);
            setInspect(null);
          }}
          remove={() => void remove(inspect)}
        />
      )}
      {guide && (
        <Modal
          title="Getting started"
          subtitle="Dataset requirements and training workflow"
          close={() => setGuide(false)}
        >
          <div className="modal-body guide">
            <h3>1. Upload a dataset</h3>
            <p>
              Use independent rows, numeric or categorical features, and at
              least 50 examples. Upload up to 20 MB, 50,000 rows, and 100
              columns.
            </p>
            <h3>2. Select the target</h3>
            <p>
              Select the target column, review the suggested task, and exclude
              identifiers, dates, and free text. Numeric labels can represent
              either a class or a continuous value — check the suggestion.
            </p>
            <h3>3. Choose where to train</h3>
            <p>
              <strong>Local:</strong> click Train and follow progress here. Your
              machine handles preprocessing, tuning, and evaluation
              automatically.
            </p>
            <p>
              <strong>Google Colab</strong> supports two automatic connections.
              MCP needs an open notebook tab. The Colab API connects directly
              after Google authorization. Keep AutoForge running in either case.
              Results are imported and verified
              automatically. You can cancel from the experiment page.
            </p>
            <h3>4. Review the selected model</h3>
            <p>
              General experiments use three-fold cross-validation on 80% of rows.
              AutoForge selects by macro F1 or RMSE and evaluates on the remaining 20%.
              Retention experiments rank by precision at your outreach capacity
              across three monthly folds and reserve the latest complete month for testing.
            </p>
            <h3>5. Put it to work</h3>
            <p>
              Download an evaluation report or model package. Try predictions
              here or use the local REST API. Keep matching dependency versions
              when loading an exported model.
            </p>
            <div className="info-box">
              <ShieldCheck size={18} />
              <p>
                Local training keeps data on your computer. Both Colab connections send the full CSV to Google, including excluded columns. Keep any notebook private.
              </p>
            </div>
            <a
              className="button secondary"
              href="/docs"
              target="_blank"
              rel="noreferrer"
            >
              Open API documentation
              <ExternalLink size={15} />
            </a>
          </div>
        </Modal>
      )}
    </div>
  );
}

function SampleCards({
  load,
  disabled,
}: {
  load: (name: string) => Promise<void>;
  disabled: boolean;
}) {
  return (
    <>
      <div className="section-heading sample-heading">
        <div>
          <h2>Sample datasets</h2>
          <p>Load a synthetic dataset for classification or regression.</p>
        </div>
      </div>
      <div className="sample-grid">
        {[
          {
            file: "customer-churn.csv",
            title: "Customer churn",
            task: "Binary classification",
            color: "purple",
          },
          {
            file: "house-prices.csv",
            title: "House prices",
            task: "Regression",
            color: "blue",
          },
          {
            file: "product-segments.csv",
            title: "Product segments",
            task: "Multiclass classification",
            color: "green",
          },
        ].map((sample) => (
          <button
            className="sample-card"
            key={sample.file}
            onClick={() => void load(sample.file)}
            disabled={disabled}
          >
            <div className={`step-icon ${sample.color}`}>
              <FileSpreadsheet size={20} />
            </div>
            <div>
              <strong>{sample.title}</strong>
              <span>{sample.task} · 240 rows</span>
            </div>
            <Plus size={18} />
          </button>
        ))}
      </div>
    </>
  );
}

function DatasetModal({
  dataset,
  close,
  train,
  remove,
}: {
  dataset: Dataset;
  close: () => void;
  train: () => void;
  remove: () => void;
}) {
  const [tab, setTab] = useState("columns");
  const [deleteConfirm, setDeleteConfirm] = useState(false);
  return (
    <Modal
      title={dataset.name}
      subtitle={`${number(dataset.profile.rows, 0)} rows · ${dataset.profile.columns.length} columns · ${number(dataset.profile.missing, 0)} missing cells`}
      close={close}
      wide
    >
      <div className="tabs">
        <button
          className={tab === "columns" ? "active" : ""}
          onClick={() => setTab("columns")}
        >
          Column profile
        </button>
        <button
          className={tab === "preview" ? "active" : ""}
          onClick={() => setTab("preview")}
        >
          Data preview
        </button>
      </div>
      <div className="modal-body">
        <div className="table-scroll">
          {tab === "columns" ? (
            <table>
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Type</th>
                  <th>Missing</th>
                  <th>Unique</th>
                  <th>Review notes</th>
                </tr>
              </thead>
              <tbody>
                {dataset.profile.columns.map((column) => (
                  <tr key={column.name}>
                    <td>
                      <strong>{column.name}</strong>
                    </td>
                    <td>
                      <span className="type-chip">{column.type}</span>
                    </td>
                    <td>{column.missing}</td>
                    <td>{number(column.unique, 0)}</td>
                    <td className="column-flags">
                      {column.flags.join(" · ") || "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <table>
              <thead>
                <tr>
                  {dataset.profile.columns.map((c) => (
                    <th key={c.name}>{c.name}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {dataset.profile.preview.map((row, index) => (
                  <tr key={index}>
                    {dataset.profile.columns.map((column) => (
                      <td key={column.name}>
                        {row[column.name] == null ? (
                          <span className="null-value">null</span>
                        ) : (
                          String(row[column.name])
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
        <p className="form-hint">
          Missing feature values are handled during training. Review potential
          identifiers and unsupported feature types before you begin.
        </p>
      </div>
      <div className="modal-footer">
        <button
          className="button danger-text"
          onClick={() => (deleteConfirm ? remove() : setDeleteConfirm(true))}
        >
          <Trash2 size={15} />
          {deleteConfirm ? "Confirm deletion" : "Delete dataset"}
        </button>
        <button className="button primary" onClick={train}>
          <FlaskConical size={16} />
          Create experiment
        </button>
      </div>
    </Modal>
  );
}

function CreateExperiment({
  retentionMode,
  datasets,
  initialDataset,
  seed,
  close,
  upload,
  created,
}: {
  datasets: Dataset[];
  retentionMode: boolean;
  initialDataset: string;
  seed: Experiment | null;
  close: () => void;
  upload: () => void;
  created: (experiment: Experiment) => Promise<void>;
}) {
  const [settings,setSettings] = useState(initialRenewal);
  const reserved = retentionMode ? [settings.account,settings.snapshot,settings.renewal] : [];
  const [datasetId, setDatasetId] = useState(initialDataset);
  const [name, setName] = useState("");
  const [target, setTarget] = useState("");
  const [task, setTask] = useState<"classification" | "regression">(
    "classification",
  );
  const [features, setFeatures] = useState<string[]>([]);
  const [execution, setExecution] = useState<"local" | "colab">("local");
  const [connection, setConnection] = useState<"api" | "mcp">("mcp");
  const [account, setAccount] = useState<{ configured: boolean; connected: boolean }>();
  const [checking, setChecking] = useState(false);
  const [connectionError, setConnectionError] = useState("");
  const direct = execution === "colab" && connection === "api";
  useEffect(() => {
    if (!direct) return;
    let current = true;
    setConnectionError("");
    request<{configured: boolean; connected: boolean}>("/colab-api")
      .then(info => { if (current) setAccount(info); })
      .catch(e => { if (current) setConnectionError(e.message); });
    return () => { current = false; };
  }, [direct]);
  async function connectGoogle() {
    setChecking(true);
    setConnectionError("");
    try {
      setAccount(await post<{configured: boolean; connected: boolean}>(
        account?.connected ? "/colab-api/disconnect" : "/colab-api/connect", {}
      ));
    } catch (e) {
      setConnectionError((e as Error).message);
    } finally {
      setChecking(false);
    }
  }
  const [budget, setBudget] = useState(5);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const dataset = datasets.find((d) => d.id === datasetId);
  useEffect(() => {
    if (!dataset) return;
    if (retentionMode) setSettings(seed?.config.retention ?? {...initialRenewal,complete_through:dataset.name==="renewal-history.csv"?"2025-08-31":""});
    if (seed && seed.dataset_id === dataset.id) {
      setTarget(seed.config.target);
      setTask(seed.config.task);
      setFeatures(seed.config.features);
      setName(seed.name + " retry");
      setExecution(seed.config.execution);
      setConnection(seed.config.colab_connection ?? "mcp");
      setBudget(seed.config.budget_minutes);
      return;
    }
    const last = dataset.profile.columns.at(-1)!;
    setTarget(last.name);
    setTask(last.suggested_task);
    setFeatures(
      dataset.profile.columns
        .filter(
          (c) =>
            c.name !== last.name &&
            !c.flags.some((f) =>
              /Potential identifier|Date column|free text|Entirely missing|Constant/.test(
                f,
              ),
            ),
        )
        .map((c) => c.name),
    );
    setName(
      dataset.name.replace(/\.csv$/i, "").replace(/[-_]/g, " ") + " experiment",
    );
  }, [dataset?.id, seed]);
  function chooseTarget(value: string) {
    setTarget(value);
    const column = dataset?.profile.columns.find((c) => c.name === value);
    if (column) setTask(column.suggested_task);
    setFeatures((old) => old.filter((f) => f !== value));
  }
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setError("");
    setBusy(true);
    try {
      const experiment = await post<Experiment>("/experiments", {
        dataset_id: datasetId,
        name,
        target,
        features:features.filter(f=>!reserved.includes(f)),
        task:retentionMode?"classification":task,
        ...(retentionMode?{retention:settings}:{}),
        execution,
        ...(execution === "colab" ? { colab_consent: "train_in_colab", colab_connection: connection } : {}),
        budget_minutes: budget,
      });
      await created(experiment);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const targetColumn = dataset?.profile.columns.find((c) => c.name === target);
  return (
    <Modal
      title="Create experiment"
      subtitle="Select a dataset, target, features, and training budget."
      close={close}
      wide
    >
      <form onSubmit={submit}>
        <div className="modal-body">
          {!datasets.length ? (
            <Empty
              icon={<Database size={27} />}
              title="Dataset required"
              text="Upload a CSV or load a sample from the Datasets page to create your first experiment."
              action={
                <button
                  type="button"
                  className="button primary"
                  onClick={upload}
                >
                  <Upload size={16} />
                  Upload CSV
                </button>
              }
            />
          ) : (
            <>
              <div className="form-row">
                <label>
                  Experiment name
                  <input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    required
                    maxLength={100}
                  />
                </label>
                <label>
                  Dataset
                  <select
                    value={datasetId}
                    onChange={(e) => setDatasetId(e.target.value)}
                  >
                    {datasets.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.name}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <div className="form-row">
                <label>
                  Target column
                  <select
                    value={target}
                    onChange={(e) => chooseTarget(e.target.value)}
                  >
                    {dataset?.profile.columns.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                  <span className="form-hint">
                    The value you want your model to predict.
                  </span>
                </label>
                <label>
                  Prediction task
                  <select
                    disabled={retentionMode}
                    value={retentionMode?"classification":task}
                    onChange={(e) => setTask(e.target.value as typeof task)}
                  >
                    <option value="classification">Classification</option>
                    <option value="regression">Regression</option>
                  </select>
                  <span className="form-hint">
                    {retentionMode ? "Renewal outcomes use binary classification." : `Suggested: ${targetColumn?.suggested_task}. You can override this.`}
                  </span>
                </label>
              </div>
              {retentionMode && dataset && <RenewalFields dataset={dataset} settings={settings} change={setSettings}/>}
              {targetColumn && (
                <div className="target-summary">
                  <span>
                    <strong>{targetColumn.unique}</strong> distinct target
                    values
                  </span>
                  <span>
                    <strong>{targetColumn.missing}</strong> {retentionMode ? "missing outcomes in source data" : "missing targets will be dropped"}
                  </span>
                  {targetColumn.summary && (
                    <span>
                      Range: {number(targetColumn.summary.min)} –{" "}
                      {number(targetColumn.summary.max)}
                    </span>
                  )}
                  {!targetColumn.summary && (
                    <div className="distribution">
                      {targetColumn.distribution.slice(0, 5).map((item) => (
                        <span key={item.value}>
                          {item.value}: <b>{item.count}</b>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}
              <div className="form-section-heading">
                <h3>
                  Features <span>{features.filter(f=>!reserved.includes(f)).length} selected</span>
                </h3>
                <button
                  className="link-button"
                  type="button"
                  onClick={() =>
                    setFeatures(
                      dataset?.profile.columns
                        .filter((c) => c.name !== target && !reserved.includes(c.name))
                        .map((c) => c.name) || [],
                    )
                  }
                >
                  Select all
                </button>
              </div>
              <div className="feature-grid">
                {dataset?.profile.columns
                  .filter((c) => c.name !== target && !reserved.includes(c.name))
                  .map((column) => (
                    <label
                      className={`feature-option ${features.includes(column.name) ? "selected" : ""}`}
                      key={column.name}
                    >
                      <input
                        type="checkbox"
                        checked={features.includes(column.name)}
                        onChange={(e) =>
                          setFeatures((old) =>
                            e.target.checked
                              ? [...old, column.name]
                              : old.filter((f) => f !== column.name),
                          )
                        }
                      />
                      <span>
                        <strong>{column.name}</strong>
                        <small>{column.flags.join(" · ") || column.type}</small>
                      </span>
                    </label>
                  ))}
              </div>
              <div className="form-section-heading">
                <h3>Where should we train?</h3>
              </div>
              <div className="execution-options">
                <button
                  type="button"
                  className={`execution-card ${execution === "local" ? "selected" : ""}`}
                  onClick={() => setExecution("local")}
                >
                  <Monitor size={22} />
                  <span>
                    <strong>On this computer</strong>
                    <small>Automatic training. Live progress here.</small>
                  </span>
                  <span className="radio-dot">
                    {execution === "local" && <i />}
                  </span>
                </button>
                <button
                  type="button"
                  className={`execution-card ${execution === "colab" ? "selected" : ""}`}
                  onClick={() => setExecution("colab")}
                >
                  <Cloud size={23} />
                  <span>
                    <strong>Google Colab</strong>
                    <small>Automatic training via MCP or API.</small>
                  </span>
                  <span className="radio-dot">
                    {execution === "colab" && <i />}
                  </span>
                </button>
              </div>
              {execution === "colab" && (
                <div className="colab-settings">
                  <label>
                    Colab connection
                    <select value={connection} disabled={checking || busy}
                      onChange={e => setConnection(e.target.value as "api" | "mcp")}>
                      <option value="mcp">Notebook via MCP</option>
                      <option value="api">Direct via Colab API</option>
                    </select>
                  </label>
                  {direct && (
                    <div className="colab-account">
                      <p role="status">
                        {checking ? "Complete Google sign-in in the browser."
                          : !account ? "Checking configuration…"
                          : !account.configured ? "Google desktop OAuth client required. Set AUTOFORGE_COLAB_CLIENT_JSON and restart AutoForge."
                          : account.connected ? "Connected · Standard CPU available"
                          : "Check access without sending data, or sign in when training starts."}
                      </p>
                      {account?.configured && (
                        <button type="button" className="button secondary"
                          onClick={() => void connectGoogle()} disabled={checking || busy}>
                          {checking && <Loader2 className="spin" size={14} />}
                          {account.connected ? "Disconnect" : "Connect Google"}
                        </button>
                      )}
                    </div>
                  )}
                  {direct && connectionError && <p role="alert">{connectionError}</p>}
                  <div className="colab-choice">
                    <ShieldCheck size={18} />
                    <p>
                      Training sends the entire <strong>{dataset?.name ?? "selected CSV"}</strong>,
                      including excluded columns, to Google Colab.
                      {direct ? " AutoForge requests a dedicated CPU runtime and releases it after training. Colab usage limits apply."
                        : " Keep the new notebook private and leave its tab open."}
                    </p>
                  </div>
                </div>
              )}
              <div className="form-section-heading">
                <h3>Search budget</h3>
              </div>
              <div className="budget-options">
                {[
                  { value: 5, label: "Quick" },
                  { value: 15, label: "Balanced" },
                  { value: 30, label: "Thorough" },
                ].map((option) => (
                  <button
                    type="button"
                    key={option.value}
                    className={budget === option.value ? "selected" : ""}
                    onClick={() => setBudget(option.value)}
                  >
                    <strong>
                      {option.label}
                      <span>{option.value} min</span>
                    </strong>
                  </button>
                ))}
              </div>
              <p className="form-hint">
                Search stops scheduling new trials at this limit. An active fit
                and final evaluation can take extra time. Longer searches do not
                guarantee better results.
              </p>
              <div className="info-box">
                <ShieldCheck size={18} />
                <p>
                  {retentionMode?"Three expanding monthly folds · Latest complete renewal month held out":"80/20 train–test split · 3-fold cross-validation · Fixed seed 42."}
                  <br />
                  {execution === "local"
                    ? "Your data stays on this computer. Local experiments train one at a time."
                    : direct ? "Keep AutoForge running. The API needs no open notebook. Results are verified automatically." : "Approve any Google prompts and keep AutoForge and the Colab tab open. Compressed experiments up to 4 MiB are supported."}
                </p>
              </div>
            </>
          )}
          {error && (
            <div className="alert error" role="alert">
              {error}
            </div>
          )}
        </div>
        {datasets.length > 0 && (
          <div className="modal-footer">
            <button type="button" className="button secondary" onClick={close}>
              Cancel
            </button>
            <button
              className="button primary"
              disabled={busy || checking || (direct && !account?.configured) || !features.length || !target || !name.trim()}
            >
              {busy ? (
                <Loader2 size={16} className="spin" />
              ) : (
                <Zap size={16} />
              )}
              {busy
                ? "Preparing…"
                : execution === "local"
                  ? "Train models"
                  : "Train in Colab"}
            </button>
          </div>
        )}
      </form>
    </Modal>
  );
}
