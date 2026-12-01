"""Reference deployment: a control plane (API, scheduler, catalog, metadata) and a data plane (CPU and
GPU worker pools running Dask / Ray, reading data where it lives) on Kubernetes - EKS on AWS by default.

``render_kubernetes(out_dir, ...)`` writes plain manifests you can review and ``kubectl apply -k``:

* ``namespace.yaml``, ``control-plane.yaml`` (the MLPilot Hub API + scheduler, a Service, HPA),
* ``dask-cluster.yaml`` (Dask scheduler + CPU worker Deployment + GPU worker Deployment) or
  ``ray-cluster.yaml`` (a KubeRay ``RayCluster`` with CPU and GPU worker groups),
* ``network-policy.yaml`` (workers talk only to the scheduler and object storage endpoints),
* ``resource-quota.yaml`` (per-tenant namespace CPU / GPU / memory limits),
* ``kustomization.yaml``.

``aws_reference()`` describes the AWS layout (EKS with CPU / GPU node groups, S3 for data and
checkpoints, RDS PostgreSQL for metadata, SQS for job coordination, KMS, Secrets Manager, CloudWatch /
OpenTelemetry) so the customer-managed mode can run entirely in the customer's own account / VPC.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _dump(path: Path, docs: list):
    import yaml
    path.write_text("---\n".join(yaml.safe_dump(d, sort_keys=False) for d in docs), encoding="utf-8")
    return path


def _container(name, image, cmd, cpu, mem, gpu=0, env=None, ports=None):
    res = {"requests": {"cpu": str(cpu), "memory": mem}, "limits": {"cpu": str(cpu), "memory": mem}}
    if gpu:
        res["limits"]["nvidia.com/gpu"] = str(gpu)
    c = {"name": name, "image": image, "command": cmd, "resources": res,
         "env": [{"name": k, "value": str(v)} for k, v in (env or {}).items()],
         "securityContext": {"runAsNonRoot": True, "allowPrivilegeEscalation": False, "readOnlyRootFilesystem": False}}
    if ports:
        c["ports"] = [{"containerPort": p} for p in ports]
    return c


def _deployment(name, ns, replicas, container, *, sa="mlpilot", node_selector=None, tolerations=None, labels=None):
    lab = {"app": name, **(labels or {})}
    spec = {"serviceAccountName": sa, "containers": [container]}
    if node_selector:
        spec["nodeSelector"] = node_selector
    if tolerations:
        spec["tolerations"] = tolerations
    return {"apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": name, "namespace": ns, "labels": lab},
            "spec": {"replicas": replicas, "selector": {"matchLabels": {"app": name}},
                     "template": {"metadata": {"labels": lab}, "spec": spec}}}


def render_kubernetes(out_dir, *, namespace: str = "mlpilot", image: str = "dataspoof/mlpilot:latest", engine: str = "dask",
                      cpu_workers: int = 4, gpu_workers: int = 0, worker_cpu: int = 4, worker_memory: str = "16Gi",
                      gpu_per_worker: int = 1, tenant: str | None = None, quota: dict | None = None,
                      database_url_secret: str = "aws-sm://mlpilot/hub#database_url", data_bucket: str = "s3://mlpilot-data",
                      service_account_role_arn: str | None = None) -> list:
    """Write Kubernetes manifests for the MLPilot platform; returns the files written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ns = f"{namespace}-{tenant}" if tenant else namespace
    files = []
    sa = {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": {"name": "mlpilot", "namespace": ns,
                                                                       **({"annotations": {"eks.amazonaws.com/role-arn": service_account_role_arn}}
                                                                          if service_account_role_arn else {})}}
    files.append(_dump(out / "namespace.yaml", [{"apiVersion": "v1", "kind": "Namespace", "metadata": {
        "name": ns, "labels": {"mlpilot/tenant": tenant or "default"}}}, sa]))
    env = {"AC_HUB_DATABASE_URL": database_url_secret, "MLPILOT_DATA": data_bucket,
           "DASK_SCHEDULER_ADDRESS": f"tcp://dask-scheduler.{ns}:8786" if engine == "dask" else "",
           "RAY_ADDRESS": f"ray://ray-head-svc.{ns}:10001" if engine == "ray" else "",
           "OTEL_EXPORTER_OTLP_ENDPOINT": "http://otel-collector.observability:4317"}
    api = _deployment("mlpilot-control-plane", ns, 2, _container("api", image, ["mlpilot", "hub", "serve", "--host", "0.0.0.0"],
                                                                   1, "2Gi", env=env, ports=[8000]), labels={"plane": "control"})
    svc = {"apiVersion": "v1", "kind": "Service", "metadata": {"name": "mlpilot-api", "namespace": ns},
           "spec": {"selector": {"app": "mlpilot-control-plane"}, "ports": [{"port": 80, "targetPort": 8000}]}}
    hpa = {"apiVersion": "autoscaling/v2", "kind": "HorizontalPodAutoscaler", "metadata": {"name": "mlpilot-control-plane", "namespace": ns},
           "spec": {"scaleTargetRef": {"apiVersion": "apps/v1", "kind": "Deployment", "name": "mlpilot-control-plane"},
                    "minReplicas": 2, "maxReplicas": 6,
                    "metrics": [{"type": "Resource", "resource": {"name": "cpu", "target": {"type": "Utilization", "averageUtilization": 70}}}]}}
    files.append(_dump(out / "control-plane.yaml", [api, svc, hpa]))
    gpu_tol = [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}]
    if engine == "dask":
        sched = _deployment("dask-scheduler", ns, 1, _container("scheduler", image, ["dask", "scheduler"], 1, "4Gi", ports=[8786, 8787]),
                            labels={"plane": "data"})
        ssvc = {"apiVersion": "v1", "kind": "Service", "metadata": {"name": "dask-scheduler", "namespace": ns},
                "spec": {"selector": {"app": "dask-scheduler"}, "ports": [{"name": "comm", "port": 8786}, {"name": "dash", "port": 8787}]}}
        cpu = _deployment("dask-cpu-workers", ns, cpu_workers, _container(
            "worker", image, ["dask", "worker", f"tcp://dask-scheduler.{ns}:8786", "--nthreads", str(worker_cpu),
                              "--memory-limit", worker_memory.replace("Gi", "GiB"), "--resources", "CPU=1"],
            worker_cpu, worker_memory, env=env), node_selector={"mlpilot/pool": "cpu"}, labels={"plane": "data"})
        docs = [sched, ssvc, cpu]
        if gpu_workers:
            docs.append(_deployment("dask-gpu-workers", ns, gpu_workers, _container(
                "worker", image, ["dask", "worker", f"tcp://dask-scheduler.{ns}:8786", "--nthreads", "1", "--resources", f"GPU={gpu_per_worker}"],
                worker_cpu, worker_memory, gpu=gpu_per_worker, env=env), node_selector={"mlpilot/pool": "gpu"}, tolerations=gpu_tol,
                labels={"plane": "data"}))
        files.append(_dump(out / "dask-cluster.yaml", docs))
    else:
        groups: list[dict[str, Any]] = [{"groupName": "cpu", "replicas": cpu_workers, "minReplicas": 0, "maxReplicas": cpu_workers * 4,
                   "rayStartParams": {}, "template": {"spec": {"nodeSelector": {"mlpilot/pool": "cpu"}, "containers": [
                       _container("ray-worker", image, None, worker_cpu, worker_memory, env=env)]}}}]
        if gpu_workers:
            groups.append({"groupName": "gpu", "replicas": gpu_workers, "minReplicas": 0, "maxReplicas": gpu_workers * 4,
                           "rayStartParams": {"num-gpus": str(gpu_per_worker)}, "template": {"spec": {
                               "nodeSelector": {"mlpilot/pool": "gpu"}, "tolerations": gpu_tol, "containers": [
                                   _container("ray-worker", image, None, worker_cpu, worker_memory, gpu=gpu_per_worker, env=env)]}}})
        for g in groups:
            g["template"]["spec"]["containers"][0].pop("command")
        ray = {"apiVersion": "ray.io/v1", "kind": "RayCluster", "metadata": {"name": "ray", "namespace": ns},
               "spec": {"enableInTreeAutoscaling": True, "headGroupSpec": {"rayStartParams": {"dashboard-host": "0.0.0.0"},
                                                                        "template": {"spec": {"containers": [
                                                                            {k: v for k, v in _container("ray-head", image, None, 2, "8Gi", env=env).items()
                                                                             if k != "command"}]}}},
                        "workerGroupSpecs": groups}}
        files.append(_dump(out / "ray-cluster.yaml", [ray]))
    netpol = {"apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy", "metadata": {"name": "data-plane-isolation", "namespace": ns},
              "spec": {"podSelector": {"matchLabels": {"plane": "data"}}, "policyTypes": ["Ingress", "Egress"],
                       "ingress": [{"from": [{"podSelector": {}}]}],
                       "egress": [{"to": [{"podSelector": {}}]}, {"ports": [{"port": 443, "protocol": "TCP"}]},
                                  {"ports": [{"port": 53, "protocol": "UDP"}]}]}}
    files.append(_dump(out / "network-policy.yaml", [netpol]))
    q = {"requests.cpu": str(quota.get("cpu", 64)) if quota else "64", "requests.memory": (quota or {}).get("memory", "256Gi"),
         "requests.nvidia.com/gpu": str((quota or {}).get("gpu", 4)), "pods": str((quota or {}).get("pods", 200))}
    files.append(_dump(out / "resource-quota.yaml", [{"apiVersion": "v1", "kind": "ResourceQuota",
                                                        "metadata": {"name": "tenant-quota", "namespace": ns}, "spec": {"hard": q}}]))
    kust = {"apiVersion": "kustomize.config.k8s.io/v1beta1", "kind": "Kustomization", "namespace": ns,
            "resources": [f.name for f in files]}
    files.append(_dump(out / "kustomization.yaml", [kust]))
    return files


def aws_reference(*, region: str = "ap-south-1") -> dict:
    """The AWS reference architecture (what to create; start small - not every service on day one)."""
    return {
        "entry": ["Amazon API Gateway or an Application Load Balancer -> EKS control-plane Service (TLS via ACM)"],
        "control_plane": ["EKS managed node group 'system' (2-3 x m6i.large): MLPilot API, scheduler, catalog, workflow manager"],
        "data_plane": ["EKS node group 'cpu' (autoscaling, label mlpilot/pool=cpu, e.g. m6i/r6i, Spot allowed)",
                       "EKS node group 'gpu' (scale-to-zero, label mlpilot/pool=gpu, taint nvidia.com/gpu, g5/g6)",
                       "Dask or KubeRay on the worker pools (render_kubernetes)"],
        "coordination": ["Amazon SQS for job queues (Amazon MSK when you need Kafka streams)"],
        "storage": ["Amazon S3: datasets, job outputs, checkpoints (SSE-KMS, versioning, lifecycle rules for tiering)",
                    "AWS Glue Data Catalog / Iceberg tables for the lake", "Amazon RDS PostgreSQL: catalog and Hub metadata",
                    "Amazon ElastiCache Redis: optional cache"],
        "security": ["IAM roles for service accounts (IRSA): least-privilege S3 / SQS / KMS access per tenant namespace",
                     "AWS KMS customer-managed keys", "AWS Secrets Manager (aws-sm:// references)", "private subnets + VPC endpoints for S3"],
        "operations": ["CloudWatch + OpenTelemetry collector -> Prometheus / Grafana", "CloudTrail for audit"],
        "region": region,
    }
