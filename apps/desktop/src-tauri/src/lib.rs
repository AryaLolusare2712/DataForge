use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Manager, State};
use tauri_plugin_dialog::DialogExt;
use uuid::Uuid;

const PROTOCOL: &str = "dataforge.desktop.v1";
const MAX_FRAME: usize = 1024 * 1024;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const WEIGHTS_OP_TIMEOUT: Duration = Duration::from_secs(60);
const URL_INSPECT_TIMEOUT: Duration = Duration::from_secs(30);
const EXPORT_TIMEOUT: Duration = Duration::from_secs(900);
const URL_IMPORT_TIMEOUT: Duration = Duration::from_secs(900);
const PLUGIN_INSTALL_TIMEOUT: Duration = Duration::from_secs(1800);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);
const SIDE_CAR_DIR: &str = "dataforge-sidecar";
#[cfg(target_os = "windows")]
const SIDE_CAR_EXECUTABLE: &str = "dataforge-sidecar.exe";
#[cfg(not(target_os = "windows"))]
const SIDE_CAR_EXECUTABLE: &str = "dataforge-sidecar";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DesktopDiagnostic {
    pub code: String,
    pub severity: String,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plugin_invocation: Option<PluginInvocationDiagnostic>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PluginInvocationDiagnostic {
    #[serde(alias = "response_received")]
    pub response_received: bool,
    #[serde(alias = "response_valid")]
    pub response_valid: bool,
    #[serde(alias = "operation_completed")]
    pub operation_completed: bool,
    #[serde(alias = "operation_phase")]
    pub operation_phase: Option<String>,
    #[serde(alias = "protocol_stage")]
    pub protocol_stage: Option<String>,
    #[serde(alias = "child_spawn_attempted")]
    pub child_spawn_attempted: bool,
    #[serde(alias = "child_exit_code")]
    pub child_exit_code: Option<i32>,
    #[serde(alias = "teardown_class")]
    pub teardown_class: Option<String>,
}

impl DesktopDiagnostic {
    fn new(code: &'static str) -> Self {
        Self {
            code: code.to_owned(),
            severity: diagnostic_severity(code).to_owned(),
            summary: diagnostic_summary(code).to_owned(),
            plugin_invocation: None,
        }
    }
}

fn diagnostic_summary(code: &str) -> &'static str {
    match code {
        "DF002" => "STATE_DB_OPEN_FAILED",
        "DF003" => "STATE_SCHEMA_UNSUPPORTED",
        "DF021" => "SCHEDULER_CLAIM_CONFLICT",
        "DF026" => "SCHEDULER_ACCOUNTING_INCONSISTENCY",
        "DF027" => "SCHEDULER_COORDINATOR_RECOVERY_FAILED",
        "DF099" => "DIAGNOSTIC_INTERNAL_ERROR",
        "DF102" => "LOCAL_SOURCE_NOT_FOUND",
        "DF103" => "LOCAL_SOURCE_UNSUPPORTED",
        "DF105" => "SOURCE_CHANGED_DURING_INGESTION",
        "DF106" => "SOURCE_ARTIFACT_INVALID",
        "DF107" => "SOURCE_HISTORY_CONFLICT",
        "DF108" => "SOURCE_LOCK_BUSY",
        "DF109" => "SOURCE_STATE_INVALID",
        "DF110" => "SOURCE_IDENTITY_COLLISION",
        "DF111" => "SOURCE_MATERIALIZATION_FAILED",
        "DF199" => "CONNECTOR_INTERNAL_ERROR",
        "DF431" => "REVIEW_SELECTION_IDENTITY_INVALID",
        "DF433" => "REVIEW_REGISTRATION_CONFLICT",
        "DF434" => "REVIEW_ITEM_NOT_FOUND",
        "DF435" => "REVIEW_STATE_TRANSITION_INVALID",
        "DF436" => "REVIEW_VERSION_CONFLICT",
        "DF438" => "REVIEW_DECISION_INVALID",
        "DF441" => "REVIEW_PACKAGE_INVALID",
        "DF444" => "REVIEW_IMPORT_STALE_ITEM",
        "DF445" => "REVIEW_REPLACEMENT_INVALID",
        "DF446" => "REVIEW_REPLACEMENT_LINEAGE_INVALID",
        "DF448" => "REVIEW_REQA_LINK_INVALID",
        "DF449" => "REVIEW_INTERNAL_ERROR",
        "DF475" => "DATASET_MANIFEST_INVALID",
        "DF476" => "DATASET_MANIFEST_ARTIFACT_MISSING",
        "DF477" => "DATASET_MANIFEST_HASH_MISMATCH",
        "DF478" => "DATASET_MANIFEST_COUNT_MISMATCH",
        "DF479" => "DATASET_IDENTITY_MISMATCH",
        "DF480" => "DATASET_EXPORT_POLICY_INVALID",
        "DF481" => "DATASET_MANIFEST_GROUP_LEAKAGE",
        "DF499" => "DATASET_INTERNAL_ERROR",
        "DF600" => "TOOL_REQUEST_INVALID",
        "DF601" => "TOOL_PERMISSION_DENIED",
        "DF602" => "TOOL_LIMIT_INVALID",
        "DF603" => "TOOL_CURSOR_INVALID",
        "DF604" => "SEARCH_INDEX_UNAVAILABLE",
        "DF605" => "SEARCH_INDEX_CORRUPT",
        "DF606" => "SEARCH_INDEX_CORPUS_MISMATCH",
        "DF607" => "SEARCH_EXECUTION_FAILED",
        "DF608" => "SEARCH_MODE_UNSUPPORTED",
        "DF609" => "JOB_REQUEST_UNSUPPORTED",
        "DF610" => "REVIEW_QUERY_INVALID",
        "DF611" => "TOOL_TRANSPORT_UNAVAILABLE",
        "DF612" => "EXPORT_DESTINATION_CONFLICT",
        "DF613" => "TOOL_TARGET_NOT_FOUND",
        "DF809" => "CLEANUP_FILTER_FAILED",
        "DF810" => "CLEANUP_DEDUP_INCONSISTENT",
        "DF812" => "INSTRUCTION_TARGET_MISSING",
        "DF900" => "PLUGIN_MANIFEST_INVALID",
        "DF901" => "PLUGIN_API_INCOMPATIBLE",
        "DF902" => "PLUGIN_PERMISSION_DENIED",
        "DF903" => "PLUGIN_UNAVAILABLE",
        "DF904" => "PLUGIN_HEALTH_FAILED",
        "DF905" => "PLUGIN_PROCESS_START_FAILED",
        "DF906" => "PLUGIN_PROCESS_CRASHED",
        "DF907" => "PLUGIN_PROTOCOL_INVALID",
        "DF908" => "PLUGIN_OPERATION_TIMEOUT",
        "DF909" => "PLUGIN_OPERATION_CANCELLED",
        "DF910" => "PLUGIN_OPERATION_FAILED",
        "DF911" => "PLUGIN_URL_UNSUPPORTED",
        "DF614" => "DESKTOP_PROTOCOL_VERSION_UNSUPPORTED",
        "DF615" => "DESKTOP_FRAME_INVALID",
        "DF616" => "DESKTOP_FRAME_TOO_LARGE",
        "DF617" => "DESKTOP_JSON_INVALID",
        "DF618" => "DESKTOP_REQUEST_INVALID",
        "DF619" => "DESKTOP_METHOD_UNSUPPORTED",
        "DF620" => "DESKTOP_SIDECAR_UNAVAILABLE",
        "DF621" => "DESKTOP_SIDECAR_START_FAILED",
        "DF622" => "DESKTOP_HANDSHAKE_FAILED",
        "DF623" => "DESKTOP_HANDSHAKE_TIMEOUT",
        "DF624" => "DESKTOP_SIDECAR_CRASHED",
        "DF625" => "DESKTOP_CHANNEL_CLOSED",
        "DF626" => "DESKTOP_REQUEST_TIMEOUT",
        "DF627" => "DESKTOP_RESPONSE_INVALID",
        "DF628" => "DESKTOP_SHUTDOWN_FAILED",
        _ => "DESKTOP_INTERNAL_ERROR",
    }
}

fn diagnostic_severity(code: &str) -> &'static str {
    match code {
        "DF021" => "INFO",
        "DF108" => "WARNING",
        "DF002" | "DF003" | "DF026" | "DF027" => "CRITICAL",
        _ => "ERROR",
    }
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BackendStatus {
    pub state: String,
    pub diagnostic: Option<DesktopDiagnostic>,
}

impl Default for BackendStatus {
    fn default() -> Self {
        Self {
            state: "starting".to_owned(),
            diagnostic: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct HealthResult {
    pub state: String,
    pub dataforge_version: String,
}

#[derive(Deserialize)]
struct SidecarHealthResult {
    state: String,
    dataforge_version: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct WorkspaceResult {
    pub state: String,
    #[serde(default)]
    pub created: Option<bool>,
    #[serde(default)]
    pub display_name: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WorkspacePreference {
    workspace: Option<PathBuf>,
}

#[derive(Clone, Debug)]
struct SelectedSource {
    path: PathBuf,
    suffix: String,
    display_name: String,
    size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SelectedFileResult {
    pub display_name: String,
    pub suffix: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct SourceIngestResult {
    pub source_asset_id: String,
    pub materialization_id: String,
    pub artifact_id: String,
    pub content_hash: String,
    pub logical_suffix: String,
    pub reused: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct UrlInspectionResult {
    pub canonical_url: String,
    pub final_url: String,
    pub url_class: String,
    pub plugin_id: String,
    pub plugin_version: String,
    pub permissions: Vec<String>,
    pub logical_suffix: String,
    pub content_type: String,
    pub content_length: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ProfileCapability {
    pub id: String,
    pub available: bool,
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ProfileListResult {
    pub profiles: Vec<ProfileCapability>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct CapabilityStatus {
    pub id: String,
    pub state: String,
    pub formats: Vec<String>,
    pub ocr_enabled: bool,
    pub reason: Option<String>,
    pub fingerprint: Option<String>,
    pub diagnostic_code: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct JobSubmissionResult {
    pub job_id: String,
    pub reused: bool,
    pub state: String,
    pub expected_task_count: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct JobTask {
    pub task_id: String,
    pub task_kind: String,
    pub state: String,
    pub state_version: u64,
    pub attempt_count: u64,
    pub attempt_outcomes: BTreeMap<String, u64>,
    pub run_id: Option<String>,
    pub diagnostic_code: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct JobDetail {
    pub job_id: String,
    pub state: String,
    pub state_version: u64,
    pub expected_task_count: u64,
    pub expected_task_set_hash: String,
    pub retry_policy_id: String,
    pub counts: BTreeMap<String, u64>,
    pub metrics: BTreeMap<String, u64>,
    pub tasks_truncated: bool,
    pub tasks: Vec<JobTask>,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
    pub can_cancel: bool,
    pub can_resume: bool,
    pub can_retry: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct JobListResult {
    pub jobs: Vec<JobDetail>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetSummary {
    pub manifest_artifact_id: String,
    pub manifest_content_hash: String,
    pub dataset_id: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
    pub manifest_schema: String,
    pub published_at: String,
    pub verification_state: String,
    pub diagnostic_code: Option<String>,
    pub counts: Option<BTreeMap<String, u64>>,
    pub split_counts: Option<BTreeMap<String, Option<u64>>>,
    pub profile_id: Option<String>,
    pub quality_ceiling: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetListResult {
    pub datasets: Vec<DatasetSummary>,
    pub next_cursor: String,
    pub end: bool,
    pub limit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetProvenanceRef {
    pub role: String,
    pub artifact_id: String,
    pub content_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetExportRef {
    pub artifact_id: String,
    pub content_hash: String,
    pub record_count: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetDetail {
    #[serde(flatten)]
    pub summary: DatasetSummary,
    pub policies: BTreeMap<String, Value>,
    pub split: BTreeMap<String, Value>,
    pub provenance: Vec<DatasetProvenanceRef>,
    pub exports: BTreeMap<String, DatasetExportRef>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetRecordPreview {
    pub record_id: String,
    pub input_preview: Option<String>,
    pub output_preview: Option<String>,
    pub source_record_id: Option<String>,
    pub source_group_id: Option<String>,
    pub source_pair_evidence_id: Option<String>,
    pub qa_status: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetPageResult {
    pub dataset_id: String,
    pub split: String,
    pub total_count: u64,
    pub start_ordinal: u64,
    pub rows: Vec<DatasetRecordPreview>,
    pub previous_cursor: String,
    pub next_cursor: String,
    pub end: bool,
    pub limit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct SearchResultRow {
    pub record_id: String,
    pub source_asset_id: String,
    pub record_content_sha256: String,
    pub record_artifact_id: String,
    pub record_artifact_hash: String,
    pub snippet: String,
    pub matched_terms: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct SearchPageResult {
    pub limit: u64,
    pub next_cursor: String,
    pub end: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct SearchResponse {
    pub dataset_id: String,
    pub manifest_artifact_id: String,
    pub manifest_content_hash: String,
    pub results: Vec<SearchResultRow>,
    pub page: SearchPageResult,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ExportPreparation {
    pub verification_state: String,
    pub manifest_artifact_id: String,
    pub manifest_content_hash: String,
    pub dataset_id: Option<String>,
    pub manifest_schema: String,
    pub quality_ceiling: String,
    pub counts: Option<BTreeMap<String, u64>>,
    pub split_counts: Option<BTreeMap<String, Option<u64>>>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ExportResult {
    pub dataset_id: String,
    pub manifest_artifact_id: String,
    pub manifest_content_hash: String,
    pub output_name: String,
    pub files: Vec<String>,
    pub result: String,
    pub quality_ceiling: String,
    pub overwrite: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ExportDestinationResult {
    pub selected: bool,
    pub display_name: Option<String>,
    pub display_path: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DiagnosticFindingView {
    pub code: String,
    pub severity: u64,
    pub stage: Option<String>,
    pub artifact: Option<String>,
    pub safe_summary: String,
    pub suggested_action: Option<String>,
    pub auto_fixable: bool,
    pub evidence: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DiagnosticReportResult {
    pub schema_version: String,
    pub command: String,
    pub ok: bool,
    pub summary: BTreeMap<String, u64>,
    pub data: BTreeMap<String, Value>,
    pub findings: Vec<DiagnosticFindingView>,
    pub findings_truncated: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DiagnosticDoctorResult {
    pub reports: Vec<DiagnosticReportResult>,
    pub capabilities: Vec<CapabilityStatus>,
    pub safe_fix_candidate_count: u64,
    pub safe_fix_available: bool,
    pub safe_fix_limit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DiagnosticFixResult {
    pub reports: Vec<DiagnosticReportResult>,
    pub fix_results: Vec<DiagnosticFindingView>,
    pub applied_count: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewFinding {
    #[serde(default)]
    pub validator_id: Option<String>,
    pub severity: String,
    #[serde(default)]
    pub detail_code: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewSummary {
    pub review_id: String,
    pub candidate_id: String,
    pub qa_result_id: String,
    pub qa_status: String,
    pub state: String,
    pub version: u64,
    pub updated_at: String,
    pub mode: String,
    pub source_preview: Option<String>,
    pub output_preview: Option<String>,
    pub source_record_id: Option<String>,
    pub source_group_id: Option<String>,
    pub findings: Vec<ReviewFinding>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewListResult {
    pub items: Vec<ReviewSummary>,
    pub next_cursor: String,
    pub end: bool,
    pub limit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewCandidateDetail {
    pub mode: String,
    pub input_preview: Option<String>,
    pub editable_input: Option<String>,
    pub edit_available: bool,
    pub target_preview: Option<String>,
    pub target_is_null: bool,
    pub lineage: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewQaDetail {
    pub status: String,
    pub qa_result_id: String,
    pub policy_id: String,
    pub findings: Vec<ReviewFinding>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewDecisionDetail {
    pub action: String,
    pub decision_id: String,
    pub actor_ref: Option<String>,
    pub accepted_at: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewReplacementDetail {
    pub candidate_id: String,
    pub input_preview: Option<String>,
    pub target_preview: Option<String>,
    pub artifact_id: String,
    pub artifact_hash: String,
    pub reqa: Option<ReviewQaDetail>,
    pub accepted_artifact_id: Option<String>,
    pub accepted_artifact_hash: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewEventDetail {
    pub event_seq: u64,
    pub event_type: String,
    pub state_after: String,
    pub item_version: u64,
    pub created_at: String,
    pub reason_code: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewDetail {
    #[serde(flatten)]
    pub summary: ReviewSummary,
    pub candidate: ReviewCandidateDetail,
    pub qa: ReviewQaDetail,
    pub decision: Option<ReviewDecisionDetail>,
    pub replacement: Option<ReviewReplacementDetail>,
    pub events: Vec<ReviewEventDetail>,
    pub provenance: BTreeMap<String, Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement_job_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
enum StrictJson {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<StrictJson>),
    Object(BTreeMap<String, StrictJson>),
}

impl StrictJson {
    fn into_value(self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(value) => Value::Bool(value),
            Self::Number(value) => Value::Number(value),
            Self::String(value) => Value::String(value),
            Self::Array(values) => Value::Array(values.into_iter().map(Self::into_value).collect()),
            Self::Object(values) => {
                let mut result = Map::new();
                for (key, value) in values {
                    result.insert(key, value.into_value());
                }
                Value::Object(result)
            }
        }
    }
}

impl<'de> Deserialize<'de> for StrictJson {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct JsonVisitor;

        impl<'de> serde::de::Visitor<'de> for JsonVisitor {
            type Value = StrictJson;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a JSON value without duplicate object keys")
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson::Null)
            }

            fn visit_none<E>(self) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson::Null)
            }

            fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson::Bool(value))
            }

            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson::Number(Number::from(value)))
            }

            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson::Number(Number::from(value)))
            }

            fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Number::from_f64(value)
                    .map(StrictJson::Number)
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson::String(value.to_owned()))
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson::String(value))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut values = Vec::new();
                while let Some(value) = seq.next_element::<StrictJson>()? {
                    values.push(value);
                }
                Ok(StrictJson::Array(values))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut values = BTreeMap::new();
                while let Some(key) = map.next_key::<String>()? {
                    if values.contains_key(&key) {
                        return Err(serde::de::Error::custom("duplicate object key"));
                    }
                    values.insert(key, map.next_value::<StrictJson>()?);
                }
                Ok(StrictJson::Object(values))
            }
        }

        deserializer.deserialize_any(JsonVisitor)
    }
}

#[derive(Debug)]
struct BridgeFault(&'static str);

impl BridgeFault {
    fn diagnostic(&self) -> DesktopDiagnostic {
        DesktopDiagnostic::new(self.0)
    }
}

#[derive(Debug)]
enum SidecarResponse {
    Success(Value),
    Diagnostic(BridgeFault, Option<PluginInvocationDiagnostic>),
}

type FrameMessage = Result<Option<Vec<u8>>, &'static str>;

struct Sidecar {
    child: Child,
    stdin: ChildStdin,
    frames: Receiver<FrameMessage>,
}

impl Sidecar {
    fn spawn(executable: &Path) -> Result<Self, BridgeFault> {
        Self::spawn_with_timeout(executable, HANDSHAKE_TIMEOUT)
    }

    fn spawn_with_timeout(
        executable: &Path,
        handshake_timeout: Duration,
    ) -> Result<Self, BridgeFault> {
        if !executable.is_file() {
            return Err(BridgeFault("DF620"));
        }
        let mut command = Command::new(executable);
        command
            .env_clear()
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONUTF8", "1");
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;

            for key in [
                "SYSTEMROOT",
                "WINDIR",
                "TEMP",
                "TMP",
                "APPDATA",
                "LOCALAPPDATA",
                "USERPROFILE",
                "COMSPEC",
                "PATHEXT",
            ] {
                if let Some(value) = std::env::var_os(key) {
                    command.env(key, value);
                }
            }
            command.creation_flags(0x0800_0000);
        }
        #[cfg(target_os = "linux")]
        {
            for key in [
                "HOME",
                "TMPDIR",
                "XDG_DATA_HOME",
                "XDG_CONFIG_HOME",
                "XDG_RUNTIME_DIR",
                "DISPLAY",
                "WAYLAND_DISPLAY",
                "DBUS_SESSION_BUS_ADDRESS",
                "LANG",
            ] {
                if let Some(value) = std::env::var_os(key) {
                    command.env(key, value);
                }
            }
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|_| BridgeFault("DF621"))?;
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            terminate_child(&mut child);
            return Err(BridgeFault("DF621"));
        };

        let (sender, frames) = mpsc::sync_channel(1);
        if thread::Builder::new()
            .name("dataforge-sidecar-stdout".to_owned())
            .spawn(move || read_frames(stdout, sender))
            .is_err()
        {
            terminate_child(&mut child);
            return Err(BridgeFault("DF621"));
        }
        if thread::Builder::new()
            .name("dataforge-sidecar-stderr".to_owned())
            .spawn(move || drain_stderr(stderr))
            .is_err()
        {
            terminate_child(&mut child);
            return Err(BridgeFault("DF621"));
        }

        let mut sidecar = Self {
            child,
            stdin,
            frames,
        };
        sidecar.write_json(&serde_json::json!({"protocol": PROTOCOL, "type": "hello"}))?;
        let frame = match sidecar.frames.recv_timeout(handshake_timeout) {
            Ok(Ok(Some(frame))) => frame,
            Ok(Ok(None)) => return Err(BridgeFault("DF622")),
            Ok(Err(code)) => return Err(BridgeFault(code)),
            Err(RecvTimeoutError::Timeout) => return Err(BridgeFault("DF623")),
            Err(RecvTimeoutError::Disconnected) => return Err(BridgeFault("DF622")),
        };
        validate_ready(&frame)?;
        Ok(sidecar)
    }

    fn write_json(&mut self, value: &Value) -> Result<(), BridgeFault> {
        let payload = serde_json::to_vec(value).map_err(|_| BridgeFault("DF629"))?;
        let frame = encode_frame(&payload).map_err(BridgeFault)?;
        self.stdin
            .write_all(&frame)
            .and_then(|_| self.stdin.flush())
            .map_err(|_| BridgeFault("DF625"))
    }

    fn request_with_timeout(
        &mut self,
        method: &'static str,
        timeout: Duration,
    ) -> Result<SidecarResponse, BridgeFault> {
        self.request_payload_with_timeout(method, &serde_json::json!({}), timeout)
    }

    fn request_payload_with_timeout(
        &mut self,
        method: &'static str,
        payload: &Value,
        timeout: Duration,
    ) -> Result<SidecarResponse, BridgeFault> {
        if self
            .child
            .try_wait()
            .map_err(|_| BridgeFault("DF624"))?
            .is_some()
        {
            return Err(BridgeFault("DF624"));
        }
        let request_id = Uuid::new_v4().to_string();
        self.write_json(&serde_json::json!({
            "protocol": PROTOCOL,
            "type": "request",
            "id": request_id,
            "method": method,
            "payload": payload,
        }))?;
        let frame = match self.frames.recv_timeout(timeout) {
            Ok(Ok(Some(frame))) => frame,
            Ok(Ok(None)) => return Err(self.closed_code()),
            Ok(Err(code)) => return Err(BridgeFault(code)),
            Err(RecvTimeoutError::Timeout) => return Err(BridgeFault("DF626")),
            Err(RecvTimeoutError::Disconnected) => return Err(self.closed_code()),
        };
        parse_response(&frame, &request_id)
    }

    fn closed_code(&mut self) -> BridgeFault {
        match self.child.try_wait() {
            Ok(Some(_)) => BridgeFault("DF624"),
            _ => BridgeFault("DF625"),
        }
    }

    fn graceful_shutdown(&mut self) -> Result<(), BridgeFault> {
        let request_id = Uuid::new_v4().to_string();
        self.write_json(&serde_json::json!({
            "protocol": PROTOCOL,
            "type": "request",
            "id": request_id,
            "method": "shutdown",
            "payload": {},
        }))?;
        let frame = match self.frames.recv_timeout(SHUTDOWN_TIMEOUT) {
            Ok(Ok(Some(frame))) => frame,
            _ => return Err(BridgeFault("DF628")),
        };
        if !matches!(
            parse_response(&frame, &request_id),
            Ok(SidecarResponse::Success(_))
        ) {
            return Err(BridgeFault("DF628"));
        }
        let deadline = Instant::now() + SHUTDOWN_TIMEOUT;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return Ok(()),
                Ok(None) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(20));
                }
                _ => return Err(BridgeFault("DF628")),
            }
        }
    }

    fn force_reap(&mut self) {
        terminate_child(&mut self.child);
    }
}

fn terminate_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        self.force_reap();
    }
}

fn read_frames<R: Read>(mut reader: R, sender: SyncSender<FrameMessage>) {
    loop {
        match read_frame(&mut reader) {
            Ok(Some(frame)) => {
                if sender.send(Ok(Some(frame))).is_err() {
                    return;
                }
            }
            Ok(None) => {
                let _ = sender.send(Ok(None));
                return;
            }
            Err(code) => {
                let _ = sender.send(Err(code));
                return;
            }
        }
    }
}

fn drain_stderr<R: Read>(mut reader: R) {
    let mut buffer = [0_u8; 4096];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) | Err(_) => return,
            Ok(_) => {} // Drop bounded operational output; never surface secrets or paths.
        }
    }
}

fn read_frame<R: Read>(reader: &mut R) -> Result<Option<Vec<u8>>, &'static str> {
    let mut prefix = [0_u8; 4];
    let mut read = 0;
    while read < prefix.len() {
        match reader.read(&mut prefix[read..]) {
            Ok(0) if read == 0 => return Ok(None),
            Ok(0) => return Err("DF615"),
            Ok(count) => read += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err("DF625"),
        }
    }
    let size = u32::from_be_bytes(prefix) as usize;
    if size == 0 {
        return Err("DF615");
    }
    if size > MAX_FRAME {
        return Err("DF616");
    }
    let mut payload = vec![0_u8; size];
    reader.read_exact(&mut payload).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            "DF615"
        } else {
            "DF625"
        }
    })?;
    Ok(Some(payload))
}

fn encode_frame(payload: &[u8]) -> Result<Vec<u8>, &'static str> {
    if payload.is_empty() {
        return Err("DF615");
    }
    if payload.len() > MAX_FRAME {
        return Err("DF616");
    }
    let size = u32::try_from(payload.len()).map_err(|_| "DF616")?;
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&size.to_be_bytes());
    frame.extend_from_slice(payload);
    Ok(frame)
}

fn parse_strict_json(payload: &[u8]) -> Result<Value, BridgeFault> {
    let mut deserializer = serde_json::Deserializer::from_slice(payload);
    let value = StrictJson::deserialize(&mut deserializer)
        .map_err(|_| BridgeFault("DF627"))?
        .into_value();
    deserializer.end().map_err(|_| BridgeFault("DF627"))?;
    Ok(value)
}

fn object_has_exact_keys(value: &Value, keys: &[&str]) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    object.len() == keys.len() && keys.iter().all(|key| object.contains_key(*key))
}

fn validate_ready(payload: &[u8]) -> Result<(), BridgeFault> {
    let value = parse_strict_json(payload)?;
    if !object_has_exact_keys(&value, &["protocol", "type", "dataforge_version"])
        || value.get("protocol").and_then(Value::as_str) != Some(PROTOCOL)
        || value.get("type").and_then(Value::as_str) != Some("ready")
        || value
            .get("dataforge_version")
            .and_then(Value::as_str)
            .is_none_or(|version| version.is_empty() || version.len() > 32)
    {
        return Err(BridgeFault("DF622"));
    }
    Ok(())
}

fn parse_response(payload: &[u8], expected_id: &str) -> Result<SidecarResponse, BridgeFault> {
    let value = parse_strict_json(payload)?;
    if !object_has_exact_keys(
        &value,
        &["protocol", "type", "id", "ok", "result", "diagnostics"],
    ) || value.get("protocol").and_then(Value::as_str) != Some(PROTOCOL)
        || value.get("type").and_then(Value::as_str) != Some("response")
        || value.get("id").and_then(Value::as_str) != Some(expected_id)
    {
        return Err(BridgeFault("DF627"));
    }
    let ok = value
        .get("ok")
        .and_then(Value::as_bool)
        .ok_or(BridgeFault("DF627"))?;
    let diagnostics = value
        .get("diagnostics")
        .and_then(Value::as_array)
        .ok_or(BridgeFault("DF627"))?;
    if ok {
        if !diagnostics.is_empty() || !value.get("result").is_some_and(Value::is_object) {
            return Err(BridgeFault("DF627"));
        }
        return Ok(SidecarResponse::Success(value["result"].clone()));
    }
    if !value.get("result").is_some_and(Value::is_null) || diagnostics.len() != 1 {
        return Err(BridgeFault("DF627"));
    }
    let diagnostic = &diagnostics[0];
    let raw_code = diagnostic
        .get("code")
        .and_then(Value::as_str)
        .ok_or(BridgeFault("DF627"))?;
    let code = diagnostic_code(raw_code).ok_or(BridgeFault("DF627"))?;
    let has_details = diagnostic.get("details").is_some();
    if (!has_details && !object_has_exact_keys(diagnostic, &["code", "severity", "summary"]))
        || (has_details
            && (code != "DF910"
                || !object_has_exact_keys(
                    diagnostic,
                    &["code", "severity", "summary", "details"],
                )))
    {
        return Err(BridgeFault("DF627"));
    }
    if diagnostic.get("severity").and_then(Value::as_str) != Some(diagnostic_severity(code))
        || diagnostic.get("summary").and_then(Value::as_str) != Some(diagnostic_summary(code))
    {
        return Err(BridgeFault("DF627"));
    }
    let details = diagnostic
        .get("details")
        .map(parse_plugin_invocation_details)
        .transpose()?;
    Ok(SidecarResponse::Diagnostic(BridgeFault(code), details))
}

fn parse_plugin_invocation_details(value: &Value) -> Result<PluginInvocationDiagnostic, BridgeFault> {
    if !object_has_exact_keys(
        value,
        &[
            "response_received",
            "response_valid",
            "operation_completed",
            "operation_phase",
            "protocol_stage",
            "child_spawn_attempted",
            "child_exit_code",
            "teardown_class",
        ],
    ) {
        return Err(BridgeFault("DF627"));
    }
    let details: PluginInvocationDiagnostic = serde_json::from_value(value.clone())
        .map_err(|_| BridgeFault("DF627"))?;
    let phase_valid = details.operation_phase.as_deref().is_none_or(|phase| {
        matches!(
            phase,
            "SPAWN"
                | "REQUEST_WRITE"
                | "RESPONSE_READ"
                | "RESPONSE_VALIDATE"
                | "OPERATION_COMPLETE"
                | "TEARDOWN"
                | "REAP"
        )
    });
    let stage_valid = details.protocol_stage.as_deref().is_none_or(|stage| {
        matches!(
            stage,
            "MANIFEST_VALIDATION"
                | "REGISTRY_VERIFICATION"
                | "CHILD_SPAWN"
                | "READY_REQUEST_WRITE"
                | "READY_RESPONSE_READ"
                | "READY_RESPONSE_VALIDATE"
                | "HEALTH_REQUEST_WRITE"
                | "HEALTH_RESPONSE_READ"
                | "HEALTH_RESPONSE_VALIDATE"
                | "OPERATION_REQUEST_WRITE"
                | "OPERATION_RESPONSE_READ"
                | "OPERATION_RESPONSE_VALIDATE"
                | "STDIN_EOF"
                | "STDOUT_DRAIN"
                | "CHILD_REAP"
        )
    });
    let teardown_valid = details.teardown_class.as_deref().is_none_or(|teardown| {
        matches!(
            teardown,
            "CLEAN_EXIT"
                | "PEER_ALREADY_EXITED_CLEANLY"
                | "PEER_EXITED_NONZERO"
                | "PEER_CLOSED_DURING_EOF"
                | "FORCED_REAP"
        )
    });
    if !phase_valid
        || !stage_valid
        || !teardown_valid
        || details
            .child_exit_code
            .is_some_and(|code| !(-255..=65535).contains(&code))
    {
        return Err(BridgeFault("DF627"));
    }
    Ok(details)
}

fn diagnostic_code(code: &str) -> Option<&'static str> {
    match code {
        "DF002" => Some("DF002"),
        "DF003" => Some("DF003"),
        "DF021" => Some("DF021"),
        "DF026" => Some("DF026"),
        "DF027" => Some("DF027"),
        "DF099" => Some("DF099"),
        "DF102" => Some("DF102"),
        "DF103" => Some("DF103"),
        "DF105" => Some("DF105"),
        "DF106" => Some("DF106"),
        "DF107" => Some("DF107"),
        "DF108" => Some("DF108"),
        "DF109" => Some("DF109"),
        "DF110" => Some("DF110"),
        "DF111" => Some("DF111"),
        "DF199" => Some("DF199"),
        "DF431" => Some("DF431"),
        "DF433" => Some("DF433"),
        "DF434" => Some("DF434"),
        "DF435" => Some("DF435"),
        "DF436" => Some("DF436"),
        "DF438" => Some("DF438"),
        "DF441" => Some("DF441"),
        "DF444" => Some("DF444"),
        "DF445" => Some("DF445"),
        "DF446" => Some("DF446"),
        "DF448" => Some("DF448"),
        "DF449" => Some("DF449"),
        "DF475" => Some("DF475"),
        "DF476" => Some("DF476"),
        "DF477" => Some("DF477"),
        "DF478" => Some("DF478"),
        "DF479" => Some("DF479"),
        "DF480" => Some("DF480"),
        "DF481" => Some("DF481"),
        "DF499" => Some("DF499"),
        "DF600" => Some("DF600"),
        "DF601" => Some("DF601"),
        "DF602" => Some("DF602"),
        "DF603" => Some("DF603"),
        "DF604" => Some("DF604"),
        "DF605" => Some("DF605"),
        "DF606" => Some("DF606"),
        "DF607" => Some("DF607"),
        "DF608" => Some("DF608"),
        "DF609" => Some("DF609"),
        "DF610" => Some("DF610"),
        "DF611" => Some("DF611"),
        "DF612" => Some("DF612"),
        "DF613" => Some("DF613"),
        "DF809" => Some("DF809"),
        "DF810" => Some("DF810"),
        "DF812" => Some("DF812"),
        "DF900" => Some("DF900"),
        "DF901" => Some("DF901"),
        "DF902" => Some("DF902"),
        "DF903" => Some("DF903"),
        "DF904" => Some("DF904"),
        "DF905" => Some("DF905"),
        "DF906" => Some("DF906"),
        "DF907" => Some("DF907"),
        "DF908" => Some("DF908"),
        "DF909" => Some("DF909"),
        "DF910" => Some("DF910"),
        "DF911" => Some("DF911"),
        "DF614" => Some("DF614"),
        "DF615" => Some("DF615"),
        "DF616" => Some("DF616"),
        "DF617" => Some("DF617"),
        "DF618" => Some("DF618"),
        "DF619" => Some("DF619"),
        "DF620" => Some("DF620"),
        "DF621" => Some("DF621"),
        "DF622" => Some("DF622"),
        "DF623" => Some("DF623"),
        "DF624" => Some("DF624"),
        "DF625" => Some("DF625"),
        "DF626" => Some("DF626"),
        "DF627" => Some("DF627"),
        "DF628" => Some("DF628"),
        "DF629" => Some("DF629"),
        _ => None,
    }
}

fn sidecar_path(resource_dir: &Path) -> PathBuf {
    resource_dir.join(SIDE_CAR_DIR).join(SIDE_CAR_EXECUTABLE)
}

struct Bridge {
    child: Option<Sidecar>,
    status: BackendStatus,
    initial_attempted: bool,
    ever_connected: bool,
    restart_attempted: bool,
    last_plugin_invocation_diagnostic: Option<PluginInvocationDiagnostic>,
}

impl Default for Bridge {
    fn default() -> Self {
        Self {
            child: None,
            status: BackendStatus::default(),
            initial_attempted: false,
            ever_connected: false,
            restart_attempted: false,
            last_plugin_invocation_diagnostic: None,
        }
    }
}

impl Bridge {
    fn start(&mut self, executable: &Path) -> Result<(), BridgeFault> {
        if self.child.is_some() {
            return Ok(());
        }
        if self.initial_attempted {
            if !self.ever_connected || self.restart_attempted {
                return Err(BridgeFault("DF620"));
            }
            self.restart_attempted = true;
        } else {
            self.initial_attempted = true;
        }
        self.status = BackendStatus {
            state: "starting".to_owned(),
            diagnostic: None,
        };
        match Sidecar::spawn(executable) {
            Ok(child) => {
                self.child = Some(child);
                self.ever_connected = true;
                self.status = BackendStatus {
                    state: "connected".to_owned(),
                    diagnostic: None,
                };
                Ok(())
            }
            Err(fault) => {
                self.status = BackendStatus {
                    state: if matches!(fault.0, "DF620" | "DF621" | "DF622" | "DF623") {
                        "unavailable".to_owned()
                    } else {
                        "disconnected".to_owned()
                    },
                    diagnostic: Some(fault.diagnostic()),
                };
                Err(fault)
            }
        }
    }

    fn request(
        &mut self,
        executable: &Path,
        method: &'static str,
        retry_start: bool,
    ) -> Result<Value, BridgeFault> {
        self.request_payload(executable, method, &serde_json::json!({}), retry_start)
    }

    fn request_payload(
        &mut self,
        executable: &Path,
        method: &'static str,
        payload: &Value,
        retry_start: bool,
    ) -> Result<Value, BridgeFault> {
        self.request_payload_with_timeout(executable, method, payload, retry_start, REQUEST_TIMEOUT)
    }

    fn request_payload_with_timeout(
        &mut self,
        executable: &Path,
        method: &'static str,
        payload: &Value,
        retry_start: bool,
        timeout: Duration,
    ) -> Result<Value, BridgeFault> {
        if method == "plugin.invoke" {
            self.last_plugin_invocation_diagnostic = None;
        }
        if self.child.is_none() && retry_start {
            self.start(executable)?;
        }
        let Some(sidecar) = self.child.as_mut() else {
            return Err(BridgeFault("DF620"));
        };
        let response = if payload.as_object().is_some_and(Map::is_empty) {
            sidecar.request_with_timeout(method, timeout)
        } else {
            sidecar.request_payload_with_timeout(method, payload, timeout)
        };
        match response {
            Ok(SidecarResponse::Success(result)) => Ok(result),
            Ok(SidecarResponse::Diagnostic(fault, details)) => {
                if method == "plugin.invoke" && fault.0 == "DF910" {
                    self.last_plugin_invocation_diagnostic = details;
                }
                Err(fault)
            }
            Err(fault) => {
                self.status = BackendStatus {
                    state: "disconnected".to_owned(),
                    diagnostic: Some(fault.diagnostic()),
                };
                if let Some(mut child) = self.child.take() {
                    child.force_reap();
                }
                Err(fault)
            }
        }
    }

    fn shutdown(&mut self) -> Result<(), BridgeFault> {
        let Some(mut child) = self.child.take() else {
            self.status = BackendStatus {
                state: "disconnected".to_owned(),
                diagnostic: None,
            };
            return Ok(());
        };
        let result = child.graceful_shutdown();
        if result.is_err() {
            child.force_reap();
            self.status = BackendStatus {
                state: "disconnected".to_owned(),
                diagnostic: Some(DesktopDiagnostic::new("DF628")),
            };
            return Err(BridgeFault("DF628"));
        }
        self.status = BackendStatus {
            state: "disconnected".to_owned(),
            diagnostic: None,
        };
        Ok(())
    }

    fn status(&mut self) -> BackendStatus {
        let exited = self
            .child
            .as_mut()
            .and_then(|sidecar| sidecar.child.try_wait().ok().flatten())
            .is_some();
        if exited {
            self.child.take();
            self.status = BackendStatus {
                state: "disconnected".to_owned(),
                diagnostic: Some(DesktopDiagnostic::new("DF624")),
            };
        }
        self.status.clone()
    }
}

fn lock_bridge(state: &Mutex<Bridge>) -> Result<MutexGuard<'_, Bridge>, DesktopDiagnostic> {
    state.lock().map_err(|_| DesktopDiagnostic::new("DF629"))
}

fn resource_sidecar_path(app: &tauri::AppHandle) -> Result<PathBuf, DesktopDiagnostic> {
    #[cfg(debug_assertions)]
    {
        // Development uses the same fixed project-local build output, never a UI-supplied path.
        let _ = app;
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("sidecar")
            .join("dist");
        return Ok(sidecar_path(&root));
    }
    #[cfg(not(debug_assertions))]
    {
        let resource_dir = app
            .path()
            .resource_dir()
            .map_err(|_| DesktopDiagnostic::new("DF620"))?;
        Ok(sidecar_path(&resource_dir.join(SIDE_CAR_DIR).join("dist")))
    }
}

fn preference_path(app: &tauri::AppHandle) -> Result<PathBuf, DesktopDiagnostic> {
    app.path()
        .app_config_dir()
        .map(|directory| directory.join("desktop-preferences.json"))
        .map_err(|_| DesktopDiagnostic::new("DF629"))
}

fn load_workspace_preference(app: &tauri::AppHandle) -> WorkspacePreference {
    let Ok(path) = preference_path(app) else {
        return WorkspacePreference::default();
    };
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<WorkspacePreference>(&bytes).ok())
        .unwrap_or_default()
}

fn save_workspace_preference(
    app: &tauri::AppHandle,
    workspace: &Path,
) -> Result<(), DesktopDiagnostic> {
    let path = preference_path(app)?;
    let parent = path
        .parent()
        .ok_or_else(|| DesktopDiagnostic::new("DF629"))?;
    fs::create_dir_all(parent).map_err(|_| DesktopDiagnostic::new("DF629"))?;
    let temporary = parent.join(format!("desktop-preferences.{}.tmp", Uuid::new_v4()));
    let bytes = serde_json::to_vec(&WorkspacePreference {
        workspace: Some(workspace.to_path_buf()),
    })
    .map_err(|_| DesktopDiagnostic::new("DF629"))?;
    let result = fs::write(&temporary, bytes)
        .and_then(|()| {
            #[cfg(target_os = "windows")]
            if let Err(err) = fs::remove_file(&path) {
                if err.kind() != io::ErrorKind::NotFound {
                    return Err(err);
                }
            }
            fs::rename(&temporary, &path)
        })
        .map_err(|_| DesktopDiagnostic::new("DF629"));
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

fn checked_workspace_path(
    preferences: &Mutex<WorkspacePreference>,
) -> Result<PathBuf, DesktopDiagnostic> {
    preferences
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .workspace
        .clone()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))
}

fn call_sidecar<T: DeserializeOwned>(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    method: &'static str,
    payload: Value,
) -> Result<T, DesktopDiagnostic> {
    let executable = resource_sidecar_path(app)?;
    let mut bridge = lock_bridge(bridge)?;
    let value = bridge
        .request_payload(&executable, method, &payload, true)
        .map_err(|fault| fault.diagnostic())?;
    serde_json::from_value(value).map_err(|_| DesktopDiagnostic::new("DF627"))
}

fn call_sidecar_with_timeout<T: DeserializeOwned>(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    method: &'static str,
    payload: Value,
    timeout: Duration,
) -> Result<T, DesktopDiagnostic> {
    let executable = resource_sidecar_path(app)?;
    let mut bridge = lock_bridge(bridge)?;
    let value = bridge
        .request_payload_with_timeout(&executable, method, &payload, true, timeout)
        .map_err(|fault| fault.diagnostic())?;
    serde_json::from_value(value).map_err(|_| DesktopDiagnostic::new("DF627"))
}

fn workspace_request_with_timeout<T: DeserializeOwned + Serialize>(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    preferences: &Mutex<WorkspacePreference>,
    method: &'static str,
    mut payload: Value,
    timeout: Duration,
) -> Result<T, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences)?;
    let object = payload
        .as_object_mut()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    object.insert("workspace".to_owned(), serde_json::json!(workspace));
    call_sidecar_with_timeout(app, bridge, method, payload, timeout)
}

fn workspace_data_request<T: DeserializeOwned + Serialize>(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    preferences: &Mutex<WorkspacePreference>,
    method: &'static str,
    payload: Value,
) -> Result<T, DesktopDiagnostic> {
    workspace_request_with_timeout(app, bridge, preferences, method, payload, REQUEST_TIMEOUT)
}

fn workspace_long_request<T: DeserializeOwned + Serialize>(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    preferences: &Mutex<WorkspacePreference>,
    method: &'static str,
    payload: Value,
) -> Result<T, DesktopDiagnostic> {
    workspace_request_with_timeout(app, bridge, preferences, method, payload, EXPORT_TIMEOUT)
}

fn workspace_display_name(path: &Path) -> Option<String> {
    path.file_name()
        .map(|name| name.to_string_lossy().chars().take(160).collect())
}

fn validate_workspace_selection(path: &Path) -> Result<(), DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF003"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(DesktopDiagnostic::new("DF003"));
    }
    Ok(())
}

fn validate_source_selection(path: &Path) -> Result<SelectedSource, DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF102"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    let suffix = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| format!(".{}", extension.to_ascii_lowercase()))
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?;
    if ![
        ".txt", ".md", ".srt", ".vtt", ".ass", ".ssa", ".pdf", ".docx", ".pptx", ".wav", ".mp3",
        ".m4a", ".flac", ".aac", ".ogg", ".mp4", ".mov", ".mkv", ".webm",
    ]
    .contains(&suffix.as_str())
    {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    let display_name = path
        .file_name()
        .map(|name| name.to_string_lossy().chars().take(240).collect::<String>())
        .filter(|name| !name.is_empty())
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?;
    Ok(SelectedSource {
        path: path.to_path_buf(),
        suffix,
        display_name,
        size_bytes: metadata.len(),
    })
}

fn selected_source_result(source: &SelectedSource) -> SelectedFileResult {
    SelectedFileResult {
        display_name: source.display_name.clone(),
        suffix: source.suffix.clone(),
        size_bytes: source.size_bytes,
    }
}

#[tauri::command]
fn initialize_backend(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
) -> Result<BackendStatus, DesktopDiagnostic> {
    let executable = resource_sidecar_path(&app)?;
    let mut bridge = lock_bridge(state.inner())?;
    if let Err(fault) = bridge.start(&executable) {
        return Err(fault.diagnostic());
    }
    Ok(bridge.status())
}

#[tauri::command]
fn backend_status(state: State<'_, Mutex<Bridge>>) -> Result<BackendStatus, DesktopDiagnostic> {
    Ok(lock_bridge(state.inner())?.status())
}

#[tauri::command]
fn health_ping(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
) -> Result<HealthResult, DesktopDiagnostic> {
    let executable = resource_sidecar_path(&app)?;
    let mut bridge = lock_bridge(state.inner())?;
    let value = bridge
        .request(&executable, "health.ping", true)
        .map_err(|fault| fault.diagnostic())?;
    let wire: SidecarHealthResult =
        serde_json::from_value(value).map_err(|_| DesktopDiagnostic::new("DF627"))?;
    if wire.state != "healthy"
        || wire.dataforge_version.is_empty()
        || wire.dataforge_version.len() > 32
    {
        return Err(DesktopDiagnostic::new("DF627"));
    }
    Ok(HealthResult {
        state: wire.state,
        dataforge_version: wire.dataforge_version,
    })
}

#[tauri::command]
fn workspace_check(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    workspace_check_for(&app, state.inner(), preferences.inner())
}

fn workspace_check_for(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    preferences: &Mutex<WorkspacePreference>,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let workspace = preferences
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .workspace
        .clone();
    let Some(workspace) = workspace else {
        return Ok(WorkspaceResult {
            state: "not_selected".to_owned(),
            created: None,
            display_name: None,
        });
    };
    let mut result: WorkspaceResult = call_sidecar(
        app,
        bridge,
        "workspace.check",
        serde_json::json!({ "workspace": workspace }),
    )?;
    result.display_name = workspace_display_name(&workspace);
    Ok(result)
}

#[tauri::command]
async fn workspace_select(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    selected_source: State<'_, Mutex<Option<SelectedSource>>>,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let selection = app
        .dialog()
        .file()
        .set_title("Choose a DataForge workspace")
        .blocking_pick_folder();
    let selected = match selection {
        Some(path) => path
            .into_path()
            .map_err(|_| DesktopDiagnostic::new("DF003"))?,
        None => return workspace_check_for(&app, state.inner(), preferences.inner()),
    };
    validate_workspace_selection(&selected)?;
    save_workspace_preference(&app, &selected)?;
    preferences
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .workspace = Some(selected);
    *selected_source
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))? = None;
    workspace_check_for(&app, state.inner(), preferences.inner())
}

#[tauri::command]
fn workspace_init(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    let mut result: WorkspaceResult = call_sidecar(
        &app,
        state.inner(),
        "workspace.init",
        serde_json::json!({ "workspace": workspace }),
    )?;
    result.display_name = workspace_display_name(&workspace);
    Ok(result)
}

#[tauri::command]
async fn source_select_file(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    selected_source: State<'_, Mutex<Option<SelectedSource>>>,
) -> Result<Option<SelectedFileResult>, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    let workspace_state = workspace_check_for(&app, state.inner(), preferences.inner())?;
    if workspace_state.state != "valid" {
        return Err(DesktopDiagnostic::new("DF003"));
    }
    let selection = app
        .dialog()
        .file()
        .set_title("Choose one source file")
        .add_filter(
            "Supported source files",
            &[
                "txt", "md", "srt", "vtt", "ass", "ssa", "pdf", "docx", "pptx", "wav", "mp3",
                "m4a", "flac", "aac", "ogg", "mp4", "mov", "mkv", "webm",
            ],
        )
        .blocking_pick_file();
    let selected = match selection {
        Some(path) => path
            .into_path()
            .map_err(|_| DesktopDiagnostic::new("DF103"))?,
        None => return Ok(None),
    };
    let source = validate_source_selection(&selected)?;
    let result = selected_source_result(&source);
    *selected_source
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))? = Some(source);
    let _ = workspace;
    Ok(Some(result))
}

#[tauri::command]
fn profile_list(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    selected_source: State<'_, Mutex<Option<SelectedSource>>>,
) -> Result<ProfileListResult, DesktopDiagnostic> {
    let source = selected_source
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .clone()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    call_sidecar(
        &app,
        state.inner(),
        "profile.list",
        serde_json::json!({ "suffix": source.suffix }),
    )
}

#[tauri::command]
fn profile_list_for_suffix(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    suffix: String,
) -> Result<ProfileListResult, DesktopDiagnostic> {
    call_sidecar(
        &app,
        state.inner(),
        "profile.list",
        serde_json::json!({ "suffix": suffix }),
    )
}

#[tauri::command]
fn source_url_inspect(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    url: String,
) -> Result<UrlInspectionResult, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    call_sidecar_with_timeout(
        &app,
        state.inner(),
        "source.url.inspect",
        serde_json::json!({ "workspace": workspace, "url": url }),
        URL_INSPECT_TIMEOUT,
    )
}

#[tauri::command]
fn source_url_ingest(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    url: String,
) -> Result<SourceIngestResult, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    call_sidecar_with_timeout(
        &app,
        state.inner(),
        "source.url.ingest",
        serde_json::json!({ "workspace": workspace, "url": url }),
        URL_IMPORT_TIMEOUT,
    )
}

#[tauri::command]
fn source_ingest_file(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    selected_source: State<'_, Mutex<Option<SelectedSource>>>,
) -> Result<SourceIngestResult, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    let workspace_state = workspace_check_for(&app, state.inner(), preferences.inner())?;
    if workspace_state.state != "valid" {
        return Err(DesktopDiagnostic::new("DF003"));
    }
    let source = selected_source
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .clone()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    call_sidecar(
        &app,
        state.inner(),
        "source.ingest_file",
        serde_json::json!({ "workspace": workspace, "source": source.path }),
    )
}

#[tauri::command]
fn job_submit(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    materialization_id: String,
    profile: String,
) -> Result<JobSubmissionResult, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    call_sidecar(
        &app,
        state.inner(),
        "job.submit",
        serde_json::json!({
            "workspace": workspace,
            "materialization_id": materialization_id,
            "profile": profile,
        }),
    )
}

#[tauri::command]
fn job_list_recent(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<JobListResult, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    call_sidecar(
        &app,
        state.inner(),
        "job.list_recent",
        serde_json::json!({ "workspace": workspace }),
    )
}

#[tauri::command]
fn job_status(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    job_id: String,
) -> Result<JobDetail, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    call_sidecar(
        &app,
        state.inner(),
        "job.status",
        serde_json::json!({ "workspace": workspace, "job_id": job_id }),
    )
}

#[tauri::command]
fn job_cancel(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    job_id: String,
) -> Result<JobDetail, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    call_sidecar(
        &app,
        state.inner(),
        "job.cancel",
        serde_json::json!({ "workspace": workspace, "job_id": job_id }),
    )
}

#[tauri::command]
fn job_resume(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    job_id: String,
) -> Result<JobDetail, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    call_sidecar(
        &app,
        state.inner(),
        "job.resume",
        serde_json::json!({ "workspace": workspace, "job_id": job_id }),
    )
}

#[tauri::command]
fn job_retry(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    job_id: String,
) -> Result<JobDetail, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    call_sidecar(
        &app,
        state.inner(),
        "job.retry",
        serde_json::json!({ "workspace": workspace, "job_id": job_id }),
    )
}

#[tauri::command]
fn dataset_list(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    limit: String,
    cursor: String,
) -> Result<DatasetListResult, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "dataset.list",
        serde_json::json!({"limit": limit, "cursor": cursor}),
    )
}

#[tauri::command]
fn dataset_search_names(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    query: String,
    limit: String,
    cursor: String,
) -> Result<DatasetListResult, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "dataset.search_names",
        serde_json::json!({"query": query, "limit": limit, "cursor": cursor}),
    )
}

#[tauri::command]
fn dataset_get(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    manifest_artifact_id: String,
) -> Result<DatasetDetail, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "dataset.get",
        serde_json::json!({"manifest_artifact_id": manifest_artifact_id}),
    )
}

#[tauri::command]
fn dataset_rename(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    manifest_artifact_id: String,
    display_name: String,
) -> Result<DatasetDetail, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "dataset.rename",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "display_name": display_name,
        }),
    )
}

#[tauri::command]
fn dataset_page(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    manifest_artifact_id: String,
    split: String,
    limit: String,
    cursor: String,
) -> Result<DatasetPageResult, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "dataset.page",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "split": split,
            "limit": limit,
            "cursor": cursor,
        }),
    )
}

#[tauri::command]
fn search_query(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    manifest_artifact_id: String,
    manifest_content_hash: String,
    query: String,
    limit: String,
    cursor: String,
) -> Result<SearchResponse, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "search.query",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "manifest_content_hash": manifest_content_hash,
            "query": query,
            "limit": limit,
            "cursor": cursor,
        }),
    )
}

#[tauri::command]
async fn export_pick_destination(
    app: tauri::AppHandle,
    destination: State<'_, Mutex<Option<PathBuf>>>,
) -> Result<ExportDestinationResult, DesktopDiagnostic> {
    *destination
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))? = None;
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    app.dialog()
        .file()
        .set_title("Choose an export destination")
        .pick_folder(move |selection| {
            let _ = sender.blocking_send(selection);
        });
    let selection = receiver
        .recv()
        .await
        .ok_or_else(|| DesktopDiagnostic::new("DF601"))?;
    let Some(selection) = selection else {
        return Ok(ExportDestinationResult {
            selected: false,
            display_name: None,
            display_path: None,
        });
    };
    let path = selection
        .into_path()
        .map_err(|_| DesktopDiagnostic::new("DF601"))?;
    validate_export_destination(&path)?;
    let display_name = workspace_display_name(&path);
    let display_path = path
        .to_str()
        .ok_or_else(|| DesktopDiagnostic::new("DF601"))?
        .to_owned();
    *destination
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))? = Some(path);
    Ok(ExportDestinationResult {
        selected: true,
        display_name,
        display_path: Some(display_path),
    })
}

fn validate_export_destination(path: &Path) -> Result<(), DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF601"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(DesktopDiagnostic::new("DF601"));
    }
    Ok(())
}

#[tauri::command]
fn export_prepare(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    manifest_artifact_id: String,
    manifest_content_hash: String,
) -> Result<ExportPreparation, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "export.prepare",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "manifest_content_hash": manifest_content_hash,
        }),
    )
}

#[tauri::command]
fn export_run(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    destination: State<'_, Mutex<Option<PathBuf>>>,
    manifest_artifact_id: String,
    manifest_content_hash: String,
) -> Result<ExportResult, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    let root = destination
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .clone()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    validate_export_destination(&root)?;
    let payload = serde_json::json!({
        "workspace": workspace,
        "manifest_artifact_id": manifest_artifact_id,
        "manifest_content_hash": manifest_content_hash,
        "destination_root": root,
    });
    call_sidecar_with_timeout(&app, state.inner(), "export.run", payload, EXPORT_TIMEOUT)
}

#[tauri::command]
fn diagnostics_status(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<DiagnosticReportResult, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "diagnostics.status",
        serde_json::json!({}),
    )
}

#[tauri::command]
fn diagnostics_doctor(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<DiagnosticDoctorResult, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "diagnostics.doctor",
        serde_json::json!({}),
    )
}

#[tauri::command]
fn diagnostics_verify(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    kind: String,
    identifier: String,
) -> Result<DiagnosticReportResult, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "diagnostics.verify",
        serde_json::json!({"kind": kind, "identifier": identifier}),
    )
}

#[tauri::command]
fn diagnostics_fix_safe(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    confirmation: String,
    expected_count: String,
) -> Result<DiagnosticFixResult, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "diagnostics.fix_safe",
        serde_json::json!({"confirmation": confirmation, "expected_count": expected_count}),
    )
}

#[tauri::command]
fn plugin_list(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar(&app, state.inner(), "plugin.list", serde_json::json!({}))
}

#[tauri::command]
fn plugin_invoke(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    plugin_id: String,
    payload: Value,
) -> Result<Value, DesktopDiagnostic> {
    if !payload.is_object() {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    let executable = resource_sidecar_path(&app)?;
    let mut bridge = lock_bridge(state.inner())?;
    match bridge.request_payload(
        &executable,
        "plugin.invoke",
        &serde_json::json!({"plugin_id": plugin_id, "payload": payload}),
        true,
    ) {
        Ok(value) => serde_json::from_value(value).map_err(|_| DesktopDiagnostic::new("DF627")),
        Err(fault) => {
            let mut diagnostic = fault.diagnostic();
            if fault.0 == "DF910" {
                diagnostic.plugin_invocation = bridge.last_plugin_invocation_diagnostic.take();
            }
            Err(diagnostic)
        }
    }
}

#[tauri::command]
fn plugin_developer_mode_set(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    enabled: bool,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar(
        &app,
        state.inner(),
        "plugin.developer_mode.set",
        serde_json::json!({
            "enabled": if enabled { "true" } else { "false" },
            "confirmation": "OWNER_CONFIRMED_DEVELOPER_MODE",
        }),
    )
}

#[tauri::command]
fn plugin_repository_inspect(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    repository_url: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_with_timeout(
        &app,
        state.inner(),
        "plugin.repository.inspect",
        serde_json::json!({ "repository_url": repository_url }),
        URL_INSPECT_TIMEOUT,
    )
}

#[tauri::command]
fn plugin_repository_install(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    repository_url: String,
    revision: String,
    manifest_sha256: String,
    tree_sha256: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_with_timeout(
        &app,
        state.inner(),
        "plugin.repository.install",
        serde_json::json!({
            "repository_url": repository_url,
            "revision": revision,
            "manifest_sha256": manifest_sha256,
            "tree_sha256": tree_sha256,
            "confirmation": "INSTALL_PINNED_PLUGIN_REVISION",
        }),
        PLUGIN_INSTALL_TIMEOUT,
    )
}

#[tauri::command]
fn plugin_capability_install(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    capability: String,
    network_consent: bool,
) -> Result<Value, DesktopDiagnostic> {
    if !matches!(capability.as_str(), "documents" | "asr") {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    if !network_consent {
        return Err(DesktopDiagnostic::new("DF902"));
    }
    call_sidecar(
        &app,
        state.inner(),
        "plugin.capability.install",
        serde_json::json!({
            "capability": capability,
            "network_consent": if network_consent { "true" } else { "false" },
            "confirmation": "INSTALL_FIRST_PARTY_CAPABILITY",
        }),
    )
}

#[tauri::command]
async fn capability_select_path(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    key: String,
) -> Result<Value, DesktopDiagnostic> {
    let title = match key.as_str() {
        "docling_artifacts" => "Choose local Docling model assets",
        "asr_model" => "Choose a local speech recognition model",
        _ => return Err(DesktopDiagnostic::new("DF618")),
    };
    let Some(selection) = app.dialog().file().set_title(title).blocking_pick_folder() else {
        return Ok(serde_json::json!({"selected": false}));
    };
    let path = selection
        .into_path()
        .map_err(|_| DesktopDiagnostic::new("DF910"))?;
    let metadata = fs::symlink_metadata(&path).map_err(|_| DesktopDiagnostic::new("DF910"))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(DesktopDiagnostic::new("DF910"));
    }
    call_sidecar(
        &app,
        state.inner(),
        "capability.path.set",
        serde_json::json!({"key": key, "path": path}),
    )
}

#[tauri::command]
fn plugin_install_status(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    install_id: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar(
        &app,
        state.inner(),
        "plugin.install.status",
        serde_json::json!({ "install_id": install_id }),
    )
}

#[tauri::command]
fn plugin_trust_revision(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    plugin_id: String,
    repository_url: String,
    revision: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_with_timeout(
        &app,
        state.inner(),
        "plugin.trust_revision",
        serde_json::json!({
            "plugin_id": plugin_id,
            "repository_url": repository_url,
            "revision": revision,
            "confirmation": "TRUST_EXACT_PLUGIN_REVISION",
        }),
        URL_INSPECT_TIMEOUT,
    )
}

#[tauri::command]
fn plugin_set_enabled(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    plugin_id: String,
    enabled: bool,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_with_timeout(
        &app,
        state.inner(),
        "plugin.set_enabled",
        serde_json::json!({ "plugin_id": plugin_id, "enabled": if enabled { "true" } else { "false" } }),
        URL_INSPECT_TIMEOUT,
    )
}

#[tauri::command]
fn plugin_remove(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    plugin_id: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar(
        &app,
        state.inner(),
        "plugin.remove",
        serde_json::json!({
            "plugin_id": plugin_id,
            "confirmation": "REMOVE_PLUGIN_RUNTIME_ONLY",
        }),
    )
}

#[tauri::command]
fn review_list(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    state_filter: String,
    limit: String,
    cursor: String,
) -> Result<ReviewListResult, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "review.list",
        serde_json::json!({"state": state_filter, "limit": limit, "cursor": cursor}),
    )
}

#[tauri::command]
fn review_get(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    review_id: String,
) -> Result<ReviewDetail, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "review.get",
        serde_json::json!({"review_id": review_id}),
    )
}

#[tauri::command]
fn review_accept(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    review_id: String,
    expected_version: String,
) -> Result<ReviewDetail, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "review.accept",
        serde_json::json!({"review_id": review_id, "expected_version": expected_version}),
    )
}

#[tauri::command]
fn review_reject(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    review_id: String,
    expected_version: String,
    reason_code: String,
) -> Result<ReviewDetail, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "review.reject",
        serde_json::json!({
            "review_id": review_id,
            "expected_version": expected_version,
            "reason_code": reason_code,
        }),
    )
}

#[tauri::command]
fn review_edit(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    review_id: String,
    expected_version: String,
    input: String,
) -> Result<ReviewDetail, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "review.edit",
        serde_json::json!({
            "review_id": review_id,
            "expected_version": expected_version,
            "input": input,
        }),
    )
}

fn validate_regular_file_with_exts(
    path: &Path,
    allowed_exts: &[&str],
) -> Result<String, DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF102"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    let suffix = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| format!(".{}", extension.to_ascii_lowercase()))
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?;
    if !allowed_exts.contains(&suffix.as_str()) {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))
}

fn validate_checkpoint_or_file_with_exts(
    path: &Path,
    allowed_exts: &[&str],
) -> Result<String, DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF102"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    if metadata.is_dir() {
        return path
            .to_str()
            .map(str::to_owned)
            .ok_or_else(|| DesktopDiagnostic::new("DF103"));
    }
    validate_regular_file_with_exts(path, allowed_exts)
}

#[tauri::command]
fn studio_overview(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request(&app, state.inner(), preferences.inner(), "studio.overview", serde_json::json!({}))
}

#[tauri::command]
fn studio_colab_status(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request(&app, state.inner(), preferences.inner(), "studio.colab.status", serde_json::json!({}))
}

#[tauri::command]
fn studio_colab_configure(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    client_id: String,
    default_spec: String,
    execution_mode: String,
    allow_gpu_fallback: Option<bool>,
    local_python: Option<String>,
    local_device: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::json!({
        "client_id": client_id,
        "default_spec": default_spec,
        "execution_mode": execution_mode,
    });
    if let Some(enabled) = allow_gpu_fallback {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "allow_gpu_fallback".to_string(),
                Value::String(if enabled { "true" } else { "false" }.to_string()),
            );
        }
    }
    if let Some(py) = local_python {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("local_python".to_string(), Value::String(py));
        }
    }
    if let Some(dev) = local_device {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("local_device".to_string(), Value::String(dev));
        }
    }
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.colab.configure",
        payload,
    )
}

#[tauri::command]
fn studio_local_probe(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    python_executable: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(py) = python_executable.filter(|s| !s.trim().is_empty()) {
        payload.insert("python_executable".to_owned(), Value::String(py));
    }
    workspace_request_with_timeout(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.local.probe",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
}

#[tauri::command]
async fn studio_colab_login(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    client_id: String,
    pick_client_file: bool,
) -> Result<Option<Value>, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    let client_id_file = if pick_client_file {
        let selection = app
            .dialog()
            .file()
            .set_title("Select Google Desktop OAuth JSON")
            .add_filter("Google OAuth JSON", &["json"])
            .blocking_pick_file();
        let picked = match selection {
            Some(path) => path
                .into_path()
                .map_err(|_| DesktopDiagnostic::new("DF103"))?,
            None => return Ok(None),
        };
        validate_regular_file_with_exts(&picked, &[".json"])?
    } else {
        String::new()
    };
    let payload = serde_json::json!({
        "workspace": workspace,
        "client_id": client_id,
        "client_id_file": client_id_file,
    });
    let res = call_sidecar_with_timeout(
        &app,
        state.inner(),
        "studio.colab.login",
        payload,
        Duration::from_secs(240),
    )?;
    Ok(Some(res))
}

#[tauri::command]
fn studio_colab_specs(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<Value, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences.inner())?;
    call_sidecar_with_timeout(
        &app,
        state.inner(),
        "studio.colab.specs",
        serde_json::json!({ "workspace": workspace }),
        URL_INSPECT_TIMEOUT,
    )
}

#[tauri::command]
async fn studio_import_pairs_file(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<Option<Value>, DesktopDiagnostic> {
    let workspace_state = workspace_check_for(&app, state.inner(), preferences.inner())?;
    if workspace_state.state != "valid" {
        return Err(DesktopDiagnostic::new("DF003"));
    }
    let selection = app
        .dialog()
        .file()
        .set_title("Choose SFT pairs file (.jsonl, .csv, .tsv)")
        .add_filter("SFT training pairs", &["jsonl", "csv", "tsv"])
        .blocking_pick_file();
    let picked = match selection {
        Some(path) => path
            .into_path()
            .map_err(|_| DesktopDiagnostic::new("DF103"))?,
        None => return Ok(None),
    };
    let source = validate_regular_file_with_exts(&picked, &[".jsonl", ".csv", ".tsv"])?;
    let res = workspace_long_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.dataset.import_pairs",
        serde_json::json!({
            "source": source,
            "display_name": "",
        }),
    )?;
    Ok(Some(res))
}

#[tauri::command]
fn studio_pairs_list(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    trait_name: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.pairs.list",
        serde_json::json!({ "trait": trait_name }),
    )
}

#[tauri::command]
fn studio_pairs_add(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    trait_name: String,
    prompt: String,
    positive_response: String,
    negative_response: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.pairs.add",
        serde_json::json!({
            "trait": trait_name,
            "prompt": prompt,
            "positive_response": positive_response,
            "negative_response": negative_response,
        }),
    )
}

#[tauri::command]
fn studio_pairs_delete(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    pair_id: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.pairs.delete",
        serde_json::json!({ "pair_id": pair_id }),
    )
}

#[tauri::command]
fn studio_pairs_from_dataset(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    manifest_artifact_id: String,
    trait_name: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.pairs.from_dataset",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "trait": trait_name,
        }),
    )
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
fn studio_finetune_launch(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    base_model: String,
    manifest_artifact_id: String,
    epochs: String,
    lora_r: String,
    learning_rate: String,
    runtime_spec: String,
    execution_mode: String,
    vaccine_vector_id: String,
    lisa_layers: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("base_model".to_owned(), Value::String(base_model));
    payload.insert(
        "manifest_artifact_id".to_owned(),
        Value::String(manifest_artifact_id),
    );
    payload.insert("epochs".to_owned(), Value::String(epochs));
    payload.insert("lora_r".to_owned(), Value::String(lora_r));
    payload.insert("learning_rate".to_owned(), Value::String(learning_rate));
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    payload.insert("vaccine_vector_id".to_owned(), Value::String(vaccine_vector_id));
    if let Some(lisa) = lisa_layers.filter(|s| !s.trim().is_empty()) {
        payload.insert("lisa_layers".to_owned(), Value::String(lisa));
    }
    workspace_long_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.finetune.launch",
        Value::Object(payload),
    )
}

#[tauri::command]
fn studio_steering_extract(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    base_model: String,
    trait_name: String,
    layer_fraction: String,
    runtime_spec: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_long_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.steering.extract",
        serde_json::json!({
            "base_model": base_model,
            "trait": trait_name,
            "layer_fraction": layer_fraction,
            "runtime_spec": runtime_spec,
            "execution_mode": execution_mode,
        }),
    )
}

#[tauri::command]
fn studio_steering_compare(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    vector_id: String,
    prompt: String,
    prompts: Option<String>,
    alpha: String,
    bake_mode: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("vector_id".to_owned(), Value::String(vector_id));
    payload.insert("prompt".to_owned(), Value::String(prompt));
    if let Some(batch) = prompts.filter(|s| !s.trim().is_empty()) {
        payload.insert("prompts".to_owned(), Value::String(batch));
    }
    payload.insert("alpha".to_owned(), Value::String(alpha));
    payload.insert("bake_mode".to_owned(), Value::String(bake_mode));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    workspace_long_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.steering.compare",
        Value::Object(payload),
    )
}

#[tauri::command]
fn studio_adapter_compare(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    run_id: String,
    prompt: String,
    prompts: Option<String>,
    runtime_spec: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("run_id".to_owned(), Value::String(run_id));
    payload.insert("prompt".to_owned(), Value::String(prompt));
    if let Some(batch) = prompts.filter(|s| !s.trim().is_empty()) {
        payload.insert("prompts".to_owned(), Value::String(batch));
    }
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    workspace_long_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.adapter.compare",
        Value::Object(payload),
    )
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
fn studio_model_export(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    run_id: Option<String>,
    vector_id: Option<String>,
    export_format: String,
    bake_mode: String,
    alpha: String,
    output_name: Option<String>,
    runtime_spec: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("run_id".to_owned(), Value::String(id));
    }
    if let Some(vid) = vector_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("vector_id".to_owned(), Value::String(vid));
    }
    if let Some(name) = output_name.filter(|s| !s.trim().is_empty()) {
        payload.insert("output_name".to_owned(), Value::String(name));
    }
    payload.insert("export_format".to_owned(), Value::String(export_format));
    payload.insert("bake_mode".to_owned(), Value::String(bake_mode));
    payload.insert("alpha".to_owned(), Value::String(alpha));
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    workspace_long_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.model.export",
        Value::Object(payload),
    )
}

#[tauri::command]
fn studio_weights_inspect(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    run_id: Option<String>,
    path: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("run_id".to_owned(), Value::String(id));
    }
    if let Some(raw_path) = path.filter(|s| !s.trim().is_empty()) {
        let valid_path = validate_checkpoint_or_file_with_exts(Path::new(&raw_path), &[".safetensors", ".zip"])?;
        payload.insert("path".to_owned(), Value::String(valid_path));
    }
    workspace_request_with_timeout(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.weights.inspect",
        Value::Object(payload),
        WEIGHTS_OP_TIMEOUT,
    )
}

#[tauri::command]
fn studio_weights_edit(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    run_id: Option<String>,
    path: Option<String>,
    output_name: String,
    global_scale: String,
    layer_scales: Option<String>,
    zero_modules: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("run_id".to_owned(), Value::String(id));
    }
    if let Some(raw_path) = path.filter(|s| !s.trim().is_empty()) {
        let valid_path = validate_regular_file_with_exts(Path::new(&raw_path), &[".safetensors", ".zip"])?;
        payload.insert("path".to_owned(), Value::String(valid_path));
    }
    payload.insert("output_name".to_owned(), Value::String(output_name));
    payload.insert("global_scale".to_owned(), Value::String(global_scale));
    if let Some(ls) = layer_scales.filter(|s| !s.trim().is_empty()) {
        payload.insert("layer_scales".to_owned(), Value::String(ls));
    }
    if let Some(zm) = zero_modules.filter(|s| !s.trim().is_empty()) {
        payload.insert("zero_modules".to_owned(), Value::String(zm));
    }
    workspace_request_with_timeout(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.weights.edit",
        Value::Object(payload),
        WEIGHTS_OP_TIMEOUT,
    )
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
fn studio_weights_stream_bake(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    source_path: String,
    mode: String,
    vector_id: Option<String>,
    output_name: Option<String>,
    alpha: Option<String>,
    layer_indices: Option<String>,
    target_submodules: Option<String>,
    layer_scale: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let valid_src = validate_checkpoint_or_file_with_exts(Path::new(source_path.trim()), &[".safetensors"])?;
    let mut payload = serde_json::Map::new();
    payload.insert("source_path".to_owned(), Value::String(valid_src));
    payload.insert("mode".to_owned(), Value::String(mode));
    if let Some(vid) = vector_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("vector_id".to_owned(), Value::String(vid));
    }
    if let Some(out) = output_name.filter(|s| !s.trim().is_empty()) {
        payload.insert("output_name".to_owned(), Value::String(out));
    }
    if let Some(a) = alpha.filter(|s| !s.trim().is_empty()) {
        payload.insert("alpha".to_owned(), Value::String(a));
    }
    if let Some(layers) = layer_indices.filter(|s| !s.trim().is_empty()) {
        payload.insert("layer_indices".to_owned(), Value::String(layers));
    }
    if let Some(subs) = target_submodules.filter(|s| !s.trim().is_empty()) {
        payload.insert("target_submodules".to_owned(), Value::String(subs));
    }
    if let Some(scale) = layer_scale.filter(|s| !s.trim().is_empty()) {
        payload.insert("layer_scale".to_owned(), Value::String(scale));
    }
    workspace_long_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.weights.stream_bake",
        Value::Object(payload),
    )
}

#[tauri::command]
fn studio_vector_inspect(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    vector_id: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.vector.inspect",
        serde_json::json!({ "vector_id": vector_id }),
    )
}

#[tauri::command]
fn studio_vector_edit(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
    vector_id: String,
    new_trait_name: Option<String>,
    scale: String,
    clamp_abs: Option<String>,
    zero_neuron_indices: Option<String>,
    keep_top_k: Option<String>,
    normalize: bool,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("vector_id".to_owned(), Value::String(vector_id));
    payload.insert("scale".to_owned(), Value::String(scale));
    payload.insert(
        "normalize".to_owned(),
        Value::String(if normalize { "true" } else { "false" }.to_owned()),
    );
    if let Some(name) = new_trait_name.filter(|s| !s.trim().is_empty()) {
        payload.insert("new_trait_name".to_owned(), Value::String(name));
    }
    if let Some(clamp) = clamp_abs.filter(|s| !s.trim().is_empty()) {
        payload.insert("clamp_abs".to_owned(), Value::String(clamp));
    }
    if let Some(indices) = zero_neuron_indices.filter(|s| !s.trim().is_empty()) {
        payload.insert("zero_neuron_indices".to_owned(), Value::String(indices));
    }
    if let Some(top_k) = keep_top_k.filter(|s| !s.trim().is_empty()) {
        payload.insert("keep_top_k".to_owned(), Value::String(top_k));
    }
    workspace_data_request(
        &app,
        state.inner(),
        preferences.inner(),
        "studio.vector.edit",
        Value::Object(payload),
    )
}

#[tauri::command]
fn studio_runs_list(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Bridge>>,
    preferences: State<'_, Mutex<WorkspacePreference>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request(&app, state.inner(), preferences.inner(), "studio.runs.list", serde_json::json!({}))
}

#[tauri::command]
fn shutdown_backend(state: State<'_, Mutex<Bridge>>) -> Result<(), DesktopDiagnostic> {
    lock_bridge(state.inner())?
        .shutdown()
        .map_err(|fault| fault.diagnostic())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Mutex::new(Bridge::default()))
        .manage(Mutex::new(WorkspacePreference::default()))
        .manage(Mutex::new(None::<SelectedSource>))
        .manage(Mutex::new(None::<PathBuf>))
        .setup(|app| {
            let preferences = load_workspace_preference(app.handle());
            if let Ok(mut state) = app.state::<Mutex<WorkspacePreference>>().lock() {
                *state = preferences;
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            initialize_backend,
            backend_status,
            health_ping,
            workspace_check,
            workspace_select,
            workspace_init,
            source_select_file,
            profile_list,
            profile_list_for_suffix,
            source_url_inspect,
            source_url_ingest,
            source_ingest_file,
            job_submit,
            job_list_recent,
            job_status,
            job_cancel,
            job_resume,
            job_retry,
            dataset_list,
            dataset_search_names,
            dataset_get,
            dataset_rename,
            dataset_page,
            search_query,
            export_pick_destination,
            export_prepare,
            export_run,
            diagnostics_status,
            diagnostics_doctor,
            diagnostics_verify,
            diagnostics_fix_safe,
            plugin_list,
            plugin_invoke,
            plugin_developer_mode_set,
            plugin_repository_inspect,
            plugin_repository_install,
            plugin_capability_install,
            capability_select_path,
            plugin_install_status,
            plugin_trust_revision,
            plugin_set_enabled,
            plugin_remove,
            review_list,
            review_get,
            review_accept,
            review_reject,
            review_edit,
            studio_overview,
            studio_colab_status,
            studio_colab_configure,
            studio_colab_login,
            studio_colab_specs,
            studio_local_probe,
            studio_import_pairs_file,
            studio_pairs_list,
            studio_pairs_add,
            studio_pairs_delete,
            studio_pairs_from_dataset,
            studio_finetune_launch,
            studio_steering_extract,
            studio_steering_compare,
            studio_adapter_compare,
            studio_model_export,
            studio_weights_inspect,
            studio_weights_edit,
            studio_weights_stream_bake,
            studio_vector_inspect,
            studio_vector_edit,
            studio_runs_list,
            shutdown_backend
        ])
        .on_window_event(|window, event| {
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                let state = window.state::<Mutex<Bridge>>();
                if let Ok(mut bridge) = state.lock() {
                    let _ = bridge.shutdown();
                };
            }
        })
        .run(tauri::generate_context!())
        .expect("failed to run DataForge desktop shell");
}
