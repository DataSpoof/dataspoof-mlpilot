"""Hub metadata database (SQLAlchemy 2.0): PostgreSQL in production, SQLite for development."""

from __future__ import annotations

import datetime as _dt
import uuid

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint,
                        create_engine, event)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

ROLES = {"viewer": 1, "data_scientist": 2, "approver": 3, "admin": 4}
STAGES = ("dev", "qa", "staging", "production", "archived")


def utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    pass


QUOTA_KEYS = ("max_workspaces", "max_model_versions", "max_storage_bytes", "max_runs_per_day")


class Organization(Base):
    """A tenant: owns workspaces and users; quotas bound what it may use."""
    __tablename__ = "organizations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    quotas: Mapped[dict] = mapped_column(JSON, default=dict)                   # keys from QUOTA_KEYS
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Usage(Base):
    """Metered usage per organisation and day (api_calls, runs, model_versions, storage_bytes)."""
    __tablename__ = "usage"
    __table_args__ = (UniqueConstraint("org_id", "day", "kind"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    org_id: Mapped[str] = mapped_column(String(32), index=True)
    day: Mapped[str] = mapped_column(String(10))                               # YYYY-MM-DD (UTC)
    kind: Mapped[str] = mapped_column(String(40))
    amount: Mapped[float] = mapped_column(Float, default=0.0)


class Workspace(Base):
    __tablename__ = "workspaces"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    org_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)   # tenant (None: platform)
    require_approval: Mapped[bool] = mapped_column(Boolean, default=True)      # four-eyes for production
    # promotion gates checked server-side, e.g. {"min_metrics": {"test_roc_auc": 0.8}, "require_signed": true}
    policy: Mapped[dict] = mapped_column(JSON, default=dict)
    # sample data (the demo): never opened by default, listed apart and labelled in the console
    sample: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=False)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    subject: Mapped[str] = mapped_column(String(255), unique=True)            # OIDC "sub" or "local:<name>"
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)            # platform admin
    is_service: Mapped[bool] = mapped_column(Boolean, default=False)          # service account
    org_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)   # tenant (None: any)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    totp_secret: Mapped[str | None] = mapped_column(String(200), nullable=True)   # encrypted when a key is set
    totp_enabled: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    totp_last_step: Mapped[int | None] = mapped_column(Integer, nullable=True)     # stops a code being replayed
    # False: deprovisioned (SCIM "active": false, or an admin): can't sign in, tokens and sessions refused
    active: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=True)
    external_id: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)   # SCIM externalId
    user_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)     # SCIM userName (UPN)


class Membership(Base):
    __tablename__ = "memberships"
    __table_args__ = (UniqueConstraint("user_id", "workspace_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"))
    role: Mapped[str] = mapped_column(String(40))          # a built-in role (ROLES) or a custom role's name
    source: Mapped[str | None] = mapped_column(String(20), nullable=True)   # manual | scim | oidc
    user: Mapped[User] = relationship()


class ApiToken(Base):
    __tablename__ = "api_tokens"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    name: Mapped[str] = mapped_column(String(100))
    prefix: Mapped[str] = mapped_column(String(12))
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)          # sha256; the token itself is never stored
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    # what the token may do: None = everything its owner can; else a subset of "read", "write", "predict"
    scopes: Mapped[list | None] = mapped_column(JSON, nullable=True)
    workspace: Mapped[str | None] = mapped_column(String(100), nullable=True)   # confined to this workspace
    mfa: Mapped[bool | None] = mapped_column(Boolean, nullable=True)            # created from a second-factor session
    user: Mapped[User] = relationship()


class WebSession(Base):
    """A browser sign-in: the Console holds only an HttpOnly cookie, never the token itself."""
    __tablename__ = "web_sessions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    secret_hash: Mapped[str] = mapped_column(String(64), unique=True)         # sha256 of the cookie value
    csrf_hash: Mapped[str] = mapped_column(String(64))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_seen_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True))
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    scopes: Mapped[list | None] = mapped_column(JSON, nullable=True)          # copied from the token used to sign in
    workspace: Mapped[str | None] = mapped_column(String(100), nullable=True)
    mfa_until: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user: Mapped[User] = relationship()


class DeploymentKey(Base):
    """A key that can only call one deployment's prediction endpoint (``POST /v1/predict/<deployment>``)."""
    __tablename__ = "deployment_keys"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    deployment: Mapped[str] = mapped_column(String(100), index=True)
    name: Mapped[str] = mapped_column(String(100))
    prefix: Mapped[str] = mapped_column(String(12))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)            # sha256; the key itself is never stored
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    allowed_ips: Mapped[list | None] = mapped_column(JSON, nullable=True)       # CIDRs; None = anywhere
    daily_quota: Mapped[int | None] = mapped_column(Integer, nullable=True)     # records per UTC day
    used_day: Mapped[str | None] = mapped_column(String(10), nullable=True)
    used_today: Mapped[int] = mapped_column(Integer, default=0)
    last_used_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    experiment: Mapped[str] = mapped_column(String(100), index=True)
    name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20), default="running")
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    tags: Mapped[dict] = mapped_column(JSON, default=dict)
    datasets: Mapped[list] = mapped_column(JSON, default=list)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    started_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ended_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("workspace_id", "model_name", "version"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    model_name: Mapped[str] = mapped_column(String(100), index=True)
    version: Mapped[int] = mapped_column(Integer)
    stage: Mapped[str] = mapped_column(String(20), default="dev")
    task: Mapped[str | None] = mapped_column(String(30), nullable=True)
    target: Mapped[str | None] = mapped_column(String(200), nullable=True)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("runs.id"), nullable=True)
    artifact_uri: Mapped[str] = mapped_column(String(500))
    artifact_sha256: Mapped[str] = mapped_column(String(64))
    model_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    signed: Mapped[bool] = mapped_column(Boolean, default=False)
    artifact_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    risk: Mapped[str | None] = mapped_column(String(10), nullable=True)      # low | medium | high (governance)
    # algorithm, input_features, feature_importance, roc_curve, confusion_matrix, train_seconds, resources ...
    details: Mapped[dict | None] = mapped_column(JSON, nullable=True, default=dict)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PromotionRequest(Base):
    __tablename__ = "promotion_requests"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    model_version_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"), index=True)
    to_stage: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20), default="pending")      # pending | approved | rejected
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    requested_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    decided_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    decision_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    decided_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    model_version: Mapped[ModelVersion] = relationship()


class MonitorResult(Base):
    __tablename__ = "monitor_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    model_name: Mapped[str] = mapped_column(String(100), index=True)
    version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    checked_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    rows: Mapped[int] = mapped_column(Integer, default=0)
    drift_share: Mapped[float | None] = mapped_column(Float, nullable=True)
    metric: Mapped[str | None] = mapped_column(String(50), nullable=True)
    metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    alerts: Mapped[list] = mapped_column(JSON, default=list)
    retrain_recommended: Mapped[bool] = mapped_column(Boolean, default=False)


class AuditEntry(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    actor: Mapped[str] = mapped_column(String(255))
    action: Mapped[str] = mapped_column(String(60), index=True)
    workspace: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    target: Mapped[str | None] = mapped_column(String(255), nullable=True)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    prev_hash: Mapped[str] = mapped_column(String(64))
    hash: Mapped[str] = mapped_column(String(64), unique=True)


# -- Command Center (2.4): projects, datasets, workflows, AutoPilot runs, deployments --------
class Project(Base):
    __tablename__ = "projects"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    domain: Mapped[str | None] = mapped_column(String(50), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="active")       # active | paused | archived
    tags: Mapped[dict] = mapped_column(JSON, default=dict)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("workspace_id", "name", "version"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id"), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(100), index=True)
    version: Mapped[int] = mapped_column(Integer)
    source: Mapped[str | None] = mapped_column(String(500), nullable=True)
    parent_id: Mapped[str | None] = mapped_column(String(32), nullable=True)   # the version it was derived from
    transform: Mapped[list] = mapped_column(JSON, default=list)               # Data Studio steps applied to the parent
    rows: Mapped[int] = mapped_column(Integer, default=0)
    columns: Mapped[int] = mapped_column(Integer, default=0)
    schema: Mapped[dict] = mapped_column(JSON, default=dict)
    profile: Mapped[dict] = mapped_column(JSON, default=dict)
    quality: Mapped[dict] = mapped_column(JSON, default=dict)
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    domain: Mapped[dict] = mapped_column(JSON, default=dict)
    fingerprint: Mapped[str] = mapped_column(String(64))
    artifact_uri: Mapped[str] = mapped_column(String(500))
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    zone: Mapped[str | None] = mapped_column(String(10), nullable=True)       # bronze | silver | gold (data lake)
    format: Mapped[str | None] = mapped_column(String(20), nullable=True)     # parquet | delta | iceberg | csv | json ...
    personal_data: Mapped[dict | None] = mapped_column(JSON, nullable=True)   # {column: {kinds, share, by}} (privacy.py)
    purpose: Mapped[str | None] = mapped_column(String(300), nullable=True)   # why it was collected (DPDP Act s.5)
    lawful_basis: Mapped[str | None] = mapped_column(String(50), nullable=True)   # consent | legitimate_use | contract ...
    retention_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    external: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=False)   # registered in place (lake)
    status: Mapped[str | None] = mapped_column(String(20), nullable=True, default="active")
    environment: Mapped[str | None] = mapped_column(String(20), nullable=True)   # production | staging | dev
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Workflow(Base):
    __tablename__ = "workflows"
    __table_args__ = (UniqueConstraint("workspace_id", "name", "version"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id"), nullable=True)
    name: Mapped[str] = mapped_column(String(100))
    version: Mapped[int] = mapped_column(Integer)
    goal: Mapped[dict] = mapped_column(JSON, default=dict)
    steps: Mapped[list] = mapped_column(JSON, default=list)
    schedule: Mapped[str | None] = mapped_column(String(100), nullable=True)
    dataset_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AutopilotRun(Base):
    __tablename__ = "autopilot_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id"), nullable=True, index=True)
    workflow_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    dataset_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    goal: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(30), default="queued")   # queued|running|waiting_approval|succeeded|failed
    steps: Mapped[list] = mapped_column(JSON, default=list)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    run_dir: Mapped[str] = mapped_column(String(500))
    model_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    requested_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Deployment(Base):
    __tablename__ = "deployments"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    model_name: Mapped[str] = mapped_column(String(100), index=True)
    version: Mapped[int] = mapped_column(Integer)
    environment: Mapped[str] = mapped_column(String(20))                 # dev | staging | production
    strategy: Mapped[str] = mapped_column(String(20), default="direct")  # direct | canary | shadow | blue_green
    traffic_pct: Mapped[int] = mapped_column(Integer, default=100)
    endpoint: Mapped[str | None] = mapped_column(String(500), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="active")    # active|canary|shadow|standby|retired|rolled_back
    replaces_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    name: Mapped[str | None] = mapped_column(String(100), nullable=True)      # e.g. customer-churn-v1
    # serving_type, platform, instances, min/max_instances, cpu, memory_gb, gpu, region, scaling ...
    config: Mapped[dict | None] = mapped_column(JSON, nullable=True, default=dict)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# -- Console (2.5): compute, data lake, incidents, drift, batch jobs, A/B tests, serving telemetry --------
class ComputeCluster(Base):
    """A compute pool jobs run on (local machine, Dask / Ray / Spark cluster, or a Kubernetes node pool)."""
    __tablename__ = "compute_clusters"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(20))                   # training | batch | automl | inference | dev
    backend: Mapped[str] = mapped_column(String(20), default="local")   # local | dask | ray | spark | kubernetes
    instance_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    nodes: Mapped[int] = mapped_column(Integer, default=1)
    vcpus: Mapped[int] = mapped_column(Integer, default=0)
    gpus: Mapped[int] = mapped_column(Integer, default=0)
    memory_gb: Mapped[float] = mapped_column(Float, default=0.0)
    hourly_cost: Mapped[float] = mapped_column(Float, default=0.0)  # USD per hour for the whole cluster
    status: Mapped[str] = mapped_column(String(20), default="running")   # running | stopped | provisioning | error
    autoscaling: Mapped[dict] = mapped_column(JSON, default=dict)   # {"enabled", "min_nodes", "max_nodes", "scale_up_cpu", "scale_down_cpu"}
    address: Mapped[str | None] = mapped_column(String(300), nullable=True)
    # description, environment (image / python), region, labels
    config: Mapped[dict | None] = mapped_column(JSON, nullable=True, default=dict)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ComputeJob(Base):
    """Any job on compute: training, batch inference, ETL, AutoML. Batch jobs submitted through the
    console really run (scoring a registered model over a dataset) and report progress here."""
    __tablename__ = "compute_jobs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    cluster_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(150))
    description: Mapped[str | None] = mapped_column(String(300), nullable=True)
    kind: Mapped[str] = mapped_column(String(20))                   # training | batch | etl | automl
    status: Mapped[str] = mapped_column(String(20), default="queued")   # queued|running|paused|completed|failed|cancelled
    progress: Mapped[float] = mapped_column(Float, default=0.0)     # 0..1
    model_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    model_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_uri: Mapped[str | None] = mapped_column(String(500), nullable=True)
    output_uri: Mapped[str | None] = mapped_column(String(500), nullable=True)
    records_total: Mapped[int] = mapped_column(Integer, default=0)
    records_done: Mapped[int] = mapped_column(Integer, default=0)
    config: Mapped[dict] = mapped_column(JSON, default=dict)        # batch_size, workers, retries, output_format, instance
    schedule: Mapped[str | None] = mapped_column(String(100), nullable=True)
    schedule_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)   # the JobSchedule that fired it
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    core_hours: Mapped[float] = mapped_column(Float, default=0.0)
    gpu_hours: Mapped[float] = mapped_column(Float, default=0.0)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    started_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    user: Mapped[User] = relationship()


class MetricPoint(Base):
    """Time series pushed by clusters, model servers and pipelines (``entity`` e.g. ``cluster:<id>``,
    ``deployment:<id>``, ``lake``; ``name`` e.g. ``cpu_pct``, ``requests``, ``latency_p95_ms``)."""
    __tablename__ = "metric_points"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(32), index=True)
    entity: Mapped[str] = mapped_column(String(120), index=True)
    name: Mapped[str] = mapped_column(String(60), index=True)
    ts: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    value: Mapped[float] = mapped_column(Float)


class RequestLog(Base):
    """Individual inference requests a model server reports (status, latency, prediction, confidence)."""
    __tablename__ = "request_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    deployment_id: Mapped[str] = mapped_column(String(32), index=True)
    ts: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    status: Mapped[int] = mapped_column(Integer, default=200)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    prediction: Mapped[str | None] = mapped_column(String(100), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)


class Connector(Base):
    """A data source the lake ingests from. ``config`` holds non-secret settings; credentials are
    secret references (``vault://``, ``aws-sm://``, ``env://``), never values."""
    __tablename__ = "connectors"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(30))
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="connected")   # connected | error | disabled
    last_checked_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(32), index=True)
    severity: Mapped[str] = mapped_column(String(10))               # critical | high | medium | low
    category: Mapped[str] = mapped_column(String(30))               # model | data_drift | data_quality | infrastructure | pipeline | other
    title: Mapped[str] = mapped_column(String(300))
    entity: Mapped[str | None] = mapped_column(String(150), nullable=True)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    incident_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class Incident(Base):
    __tablename__ = "incidents"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)   # shown as INC-<id>
    workspace_id: Mapped[str] = mapped_column(String(32), index=True)
    title: Mapped[str] = mapped_column(String(300))
    category: Mapped[str] = mapped_column(String(30))
    severity: Mapped[str] = mapped_column(String(10))
    status: Mapped[str] = mapped_column(String(20), default="open")  # open | in_progress | resolved
    model_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    environment: Mapped[str | None] = mapped_column(String(20), nullable=True)
    impact: Mapped[str | None] = mapped_column(String(300), nullable=True)
    assignee_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sla_due_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    root_cause: Mapped[dict] = mapped_column(JSON, default=dict)    # {"summary", "confidence", "evidence"}
    timeline: Mapped[list] = mapped_column(JSON, default=list)      # [{"at", "event", "by"}]
    created_by: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    acknowledged_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DriftReportRow(Base):
    """A drift comparison computed by :func:`mlpilot.monitoring.drift_report` (reference vs current)."""
    __tablename__ = "drift_reports"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(String(32), index=True)
    entity_kind: Mapped[str] = mapped_column(String(10))            # dataset | model
    entity_name: Mapped[str] = mapped_column(String(100), index=True)
    drift_type: Mapped[str] = mapped_column(String(20))             # data | feature | prediction
    reference_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    current_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    psi: Mapped[float] = mapped_column(Float, default=0.0)          # the largest feature PSI
    level: Mapped[str] = mapped_column(String(10))                  # none | moderate | high
    features: Mapped[list] = mapped_column(JSON, default=list)      # per feature: psi, level, histograms
    segments: Mapped[list] = mapped_column(JSON, default=list)
    rows_reference: Mapped[int] = mapped_column(Integer, default=0)
    rows_current: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class AbTest(Base):
    __tablename__ = "ab_tests"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(String(32), index=True)
    name: Mapped[str] = mapped_column(String(150))
    use_case: Mapped[str | None] = mapped_column(String(150), nullable=True)
    model_name: Mapped[str] = mapped_column(String(100))
    objective: Mapped[str | None] = mapped_column(String(300), nullable=True)
    primary_metric: Mapped[str] = mapped_column(String(40), default="auc")
    secondary_metrics: Mapped[list] = mapped_column(JSON, default=list)
    hypothesis: Mapped[str | None] = mapped_column(String(300), nullable=True)
    audience: Mapped[str] = mapped_column(String(100), default="All users")
    variants: Mapped[list] = mapped_column(JSON, default=list)      # [{"key": "A", "version": 1, "traffic_pct": 50}]
    status: Mapped[str] = mapped_column(String(20), default="running")   # draft | running | paused | completed | stopped
    duration_days: Mapped[int] = mapped_column(Integer, default=7)
    winner: Mapped[str | None] = mapped_column(String(5), nullable=True)
    created_by: Mapped[str] = mapped_column(String(32))
    started_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ended_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AbObservation(Base):
    """One reporting window of an A/B test variant: request count and the metric values measured on it."""
    __tablename__ = "ab_observations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    test_id: Mapped[str] = mapped_column(String(32), index=True)
    variant: Mapped[str] = mapped_column(String(5))
    ts: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    requests: Mapped[int] = mapped_column(Integer, default=0)
    segment: Mapped[str | None] = mapped_column(String(60), nullable=True)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)       # {"auc": .., "accuracy": .., "latency_p95_ms": ..}


class JobSchedule(Base):
    """A recurring (cron) or one-time job. Schedules with a batch configuration really run in the Hub
    (``config.batch``); others dispatch a queued ComputeJob for the cluster's worker to pick up."""
    __tablename__ = "job_schedules"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(20))                   # etl | training | inference | batch
    cron: Mapped[str | None] = mapped_column(String(100), nullable=True)
    run_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)   # one-time
    target: Mapped[str] = mapped_column(String(150))                # job / template the schedule runs
    cluster_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="active")   # active | paused | disabled | draft | done
    timeout_minutes: Mapped[int] = mapped_column(Integer, default=120)
    retries: Mapped[int] = mapped_column(Integer, default=3)
    retry_backoff_minutes: Mapped[int] = mapped_column(Integer, default=10)
    depends_on: Mapped[list] = mapped_column(JSON, default=list)    # schedule names that must succeed first
    config: Mapped[dict] = mapped_column(JSON, default=dict)        # {"batch": {...BatchJobIn}} for jobs the Hub runs
    last_fired_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ContainerImage(Base):
    """A container image jobs and deployments run in. Registries push builds, pulls and scan results
    to the Hub (``/api/images/...``); a scan can also run in the Hub with Trivy when it is installed."""
    __tablename__ = "container_images"
    __table_args__ = (UniqueConstraint("workspace_id", "name", "tag"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    name: Mapped[str] = mapped_column(String(150))
    tag: Mapped[str] = mapped_column(String(80))
    kind: Mapped[str] = mapped_column(String(20))                   # training | inference | automl | etl | base | custom
    registry_url: Mapped[str] = mapped_column(String(200))          # e.g. registry.example.com/team
    description: Mapped[str | None] = mapped_column(String(300), nullable=True)
    base_image: Mapped[str | None] = mapped_column(String(200), nullable=True)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    digest: Mapped[str | None] = mapped_column(String(100), nullable=True)
    architectures: Mapped[list] = mapped_column(JSON, default=list)
    frameworks: Mapped[list] = mapped_column(JSON, default=list)
    environment_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    signed: Mapped[bool] = mapped_column(Boolean, default=False)
    # {"status": "passed|failed|pending|not_scanned", "critical", "high", "medium", "low", "scanner", "at", "findings": [...]}
    scan: Mapped[dict] = mapped_column(JSON, default=dict)
    dockerfile: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PythonEnv(Base):
    """A pinned Python environment (packages and versions) jobs and images are built from."""
    __tablename__ = "python_envs"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(30))                   # ml_ds | genai | computer_vision | nlp | time_series | rag_llm | inference | etl
    python: Mapped[str] = mapped_column(String(10))
    packages: Mapped[list] = mapped_column(JSON, default=list)      # [{"name", "version"}]
    description: Mapped[str | None] = mapped_column(String(300), nullable=True)
    lock_sha256: Mapped[str] = mapped_column(String(64))
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Notebook(Base):
    """A notebook in the Data Science Workspace, stored as nbformat 4 JSON (exports as .ipynb)."""
    __tablename__ = "notebooks"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    project_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    name: Mapped[str] = mapped_column(String(150))
    experiment: Mapped[str | None] = mapped_column(String(100), nullable=True)   # runs logged from it go here
    content: Mapped[dict] = mapped_column(JSON, default=dict)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    updated_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BusinessCase(Base):
    """What a model's decisions are worth: value of a true positive, cost of a false positive / negative,
    volume. Turns model metrics into money per day and retraining into a break-even decision."""
    __tablename__ = "business_cases"
    __table_args__ = (UniqueConstraint("workspace_id", "model_name"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(32), index=True)
    model_name: Mapped[str] = mapped_column(String(100))
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RunMetric(Base):
    """One point of a run's metric history (loss per epoch, AUC per step ...)."""
    __tablename__ = "run_metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(32), index=True)
    key: Mapped[str] = mapped_column(String(100))
    step: Mapped[int] = mapped_column(Integer, default=0)
    value: Mapped[float] = mapped_column(Float)
    ts: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RunArtifact(Base):
    """A file stored with a run (checkpoints, plots, model cards, configs)."""
    __tablename__ = "run_artifacts"
    __table_args__ = (UniqueConstraint("run_id", "name"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    run_id: Mapped[str] = mapped_column(String(32), index=True)
    name: Mapped[str] = mapped_column(String(300))
    uri: Mapped[str] = mapped_column(String(500))
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    sha256: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BIModel(Base):
    """AutoBI's semantic layer for one dataset: corrections to inferred column roles, the currency, the KPI
    definitions everyone shares, and row filters applied to every query (set by admins)."""
    __tablename__ = "bi_models"
    __table_args__ = (UniqueConstraint("workspace_id", "dataset_name"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(32), index=True)
    dataset_name: Mapped[str] = mapped_column(String(150))         # applies to every version of the dataset
    settings: Mapped[dict] = mapped_column(JSON, default=dict)      # currency, target, overrides, kpis, row_filters
    updated_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BIDashboard(Base):
    """An AutoBI dashboard: its spec (KPI cards, chart tiles, filters, alert rules), sharing, and saved versions."""
    __tablename__ = "bi_dashboards"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    dataset_id: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(150))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    folder: Mapped[str | None] = mapped_column(String(100), nullable=True)
    tags: Mapped[list] = mapped_column(JSON, default=list)
    spec: Mapped[dict] = mapped_column(JSON, default=dict)
    version: Mapped[int] = mapped_column(Integer, default=1)
    history: Mapped[list] = mapped_column(JSON, default=list)       # earlier versions: {version, spec, by, at, note}
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    access: Mapped[str] = mapped_column(String(20), default="workspace")   # workspace | private
    shared_with: Mapped[list] = mapped_column(JSON, default=list)   # user ids that can see a private dashboard
    starred_by: Mapped[list] = mapped_column(JSON, default=list)    # user ids
    auto_refresh_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_refreshed_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    snapshot: Mapped[dict | None] = mapped_column(JSON, nullable=True)     # the KPI cards at the last refresh
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BIFolder(Base):
    __tablename__ = "bi_folders"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(String(32), index=True)
    name: Mapped[str] = mapped_column(String(100))
    created_by: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BIReport(Base):
    """An AutoBI report: generated from a template, a prompt or a dashboard; optionally on a schedule."""
    __tablename__ = "bi_reports"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id"), index=True)
    dataset_id: Mapped[str] = mapped_column(String(32))
    dashboard_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    name: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(30), default="executive")
    source: Mapped[str] = mapped_column(String(20), default="template")   # ai | template | dashboard
    template: Mapped[str | None] = mapped_column(String(30), nullable=True)
    prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    filters: Mapped[dict] = mapped_column(JSON, default=dict)
    cron: Mapped[str | None] = mapped_column(String(100), nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    recipients: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(20), default="ready")      # ready | running | failed
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    content: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    deliveries: Mapped[list | None] = mapped_column(JSON, nullable=True)   # last delivery result per recipient
    runs: Mapped[int] = mapped_column(Integer, default=0)
    last_run_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CustomRole(Base):
    """A named role built on a built-in one, with permissions taken away or added (see ``permissions.py``)."""
    __tablename__ = "custom_roles"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(40), unique=True)
    base: Mapped[str] = mapped_column(String(20))                    # viewer | data_scientist | approver | admin
    allow: Mapped[list] = mapped_column(JSON, default=list)          # permissions added to the base role
    deny: Mapped[list] = mapped_column(JSON, default=list)           # permissions taken away
    description: Mapped[str | None] = mapped_column(String(300), nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DirectoryGroup(Base):
    """A group pushed by the identity provider over SCIM (Azure AD / Entra ID, Okta, ...)."""
    __tablename__ = "directory_groups"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    display_name: Mapped[str] = mapped_column(String(255), unique=True)
    external_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    members: Mapped[list] = mapped_column(JSON, default=list)        # user ids
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class GroupMapping(Base):
    """Members of a directory group (SCIM group or OIDC ``groups`` claim) get ``role`` in ``workspace``
    (``*`` with ``admin``: platform admin)."""
    __tablename__ = "group_mappings"
    __table_args__ = (UniqueConstraint("group_name", "workspace"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    group_name: Mapped[str] = mapped_column(String(255), index=True)
    workspace: Mapped[str] = mapped_column(String(100))
    role: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Lease(Base):
    """A named lock with an expiry, so one of several Hub servers does a job (the scheduler)."""
    __tablename__ = "leases"
    name: Mapped[str] = mapped_column(String(100), primary_key=True)
    holder: Mapped[str] = mapped_column(String(200))
    expires_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True))


class Counter(Base):
    """Fixed-window counters shared by every Hub server (rate limits, failed sign-ins)."""
    __tablename__ = "counters"
    key: Mapped[str] = mapped_column(String(200), primary_key=True)
    window: Mapped[int] = mapped_column(Integer, primary_key=True)   # epoch seconds // window length
    count: Mapped[int] = mapped_column(Integer, default=0)
    expires_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), index=True)


class HubSetting(Base):
    """Small key-value settings stored in the database (the installed licence, ...)."""
    __tablename__ = "hub_settings"
    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


def make_engine(url: str):
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        # wait up to 30 s for a writer instead of failing after the default 5 s
        kwargs = {"connect_args": {"check_same_thread": False, "timeout": 30}}
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        file_db = ":memory:" not in url and url.rstrip("/") not in ("sqlite:", "sqlite://")

        @event.listens_for(engine, "connect")
        def _pragmas(conn, _):
            conn.execute("PRAGMA foreign_keys=ON")         # enforce foreign keys in SQLite too
            if file_db:
                # write-ahead log: reads no longer wait for a writer (the console reads in parallel while
                # background jobs write), and commits are cheaper
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
    return engine


def create_tables(engine) -> None:
    """Create missing tables. On PostgreSQL under the upgrade lock, so servers starting together on a new
    database don't race: one creates the tables, the others wait and find them."""
    if engine.dialect.name == "postgresql":
        from sqlalchemy import text
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(724109)"))
            Base.metadata.create_all(conn)
    else:
        Base.metadata.create_all(engine)


def init_db(url: str, *, migrate: bool | None = None):
    """Create tables (idempotent), bring the schema up to date (see ``migrations.py``) and return a
    session factory.

    ``migrate=None`` follows ``AC_HUB_AUTO_MIGRATE`` (default on). With it off, a database that needs
    upgrading stops the Hub with a message to run ``mlpilot hub migrate`` (the usual choice when several
    Hub servers share one database)."""
    import os
    from . import migrations
    engine = make_engine(url)
    if migrate is None:
        migrate = os.environ.get("AC_HUB_AUTO_MIGRATE", "1") != "0"
    migrations.check_not_newer(engine)
    if migrate:
        create_tables(engine)
        migrations.upgrade(engine, url=url)
    else:
        pending = migrations.pending(engine)
        if pending:
            raise RuntimeError(f"The database needs {len(pending)} upgrade(s) ({', '.join(n for _, n in pending)}): "
                               "run `mlpilot hub migrate` once, then start the Hub servers")
    return sessionmaker(engine, expire_on_commit=False)
