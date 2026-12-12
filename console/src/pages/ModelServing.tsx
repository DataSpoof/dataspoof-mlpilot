import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Code2, Layers, Rocket, Filter } from "lucide-react";
import { useConsole } from "../lib/api";
import { Button, Card, ErrorBox, Loading, PageHeader } from "../components/ui";
import { Toast } from "../components/controls";
import { DeploymentList } from "../components/deploy";
import { DeploymentDetail, DeploymentKpis } from "./Deployments";

export default function ModelServing() {
  const nav = useNavigate();
  const [selected, setSelected] = useState<string | undefined>();
  const [page, setPage] = useState(1);
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("deployments", { selected, page_size: 100 });
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  return (
    <>
      <PageHeader title="Model Serving" subtitle="Deploy, serve and scale ML models with real-time and batch inference."
        actions={<><Button icon={Layers} onClick={() => nav("/deployments/new")}>Serving Templates</Button><Button icon={Code2} onClick={() => window.open("/docs", "_blank")}>API Docs</Button>
          <Button variant="primary" icon={Rocket} onClick={() => nav("/deployments/new")}>Deploy Model</Button></>} />
      <DeploymentKpis k={d.kpis} costLabel="Inference Cost (month)" />
      <div className="grid gap-4 xl:grid-cols-[290px_1fr]">
        <Card title={`Deployed Models (${d.all.length})`} action={<Filter className="h-4 w-4 text-ink-500" />} className="self-start">
          <DeploymentList items={d.all} selected={d.selected?.id} onSelect={setSelected} page={page} setPage={setPage} />
        </Card>
        <DeploymentDetail s={d.selected} variant="serving" onToast={setToast} />
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}
