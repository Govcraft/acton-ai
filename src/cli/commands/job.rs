//! What `run-job` and `eval` share: from the flags to a started job.
//!
//! The job itself, with everything that keeps it safe, is the library's
//! [`Job`]. Here are the command's own parts of it: its flags, its files,
//! its sign-in and what it tells the person who started it.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::sampling::SamplingArgs;
use crate::cli::error::CliError;
use crate::cli::runtime::{resolve_db_path, warn_of_left_out, CliRuntime};
use crate::cli::trust::TrustArgs;
use crate::cli::ConfigSource;
use crate::job::{Job, JobError, JobErrorKind, JobFacts, JobOverrides, JobSetup};
use crate::memory::FactStoreConfig;
use crate::providers::ProviderInfo;

/// How long the end of a command waits for the last request to be counted.
pub(super) const LONGEST_COUNT: Duration = Duration::from_secs(10);

/// What a command asks of a job, beyond its name: the flags that shape the
/// request.
pub(super) struct JobFlags<'a> {
    /// The job's name in the config.
    pub(super) name: &'a str,
    /// The command, for the records of its runs.
    pub(super) command: &'static str,
    /// The provider named for this run.
    pub(super) provider: Option<&'a str>,
    /// Sampling flags, laid over the job's and the provider's settings.
    pub(super) sampling: &'a SamplingArgs,
    /// Extra request fields from the command line.
    pub(super) extra_body: Option<&'a crate::llm::ExtraBody>,
    /// A tool round limit from the command line.
    pub(super) max_rounds: Option<usize>,
    /// A schema file that replaces the job's answer mode.
    pub(super) schema: Option<&'a Path>,
    /// A proposal tools file that replaces the job's answer mode.
    pub(super) tools: Option<&'a Path>,
    /// Whether the job is told the facts saved about its project.
    pub(super) memory: bool,
    /// Whether the job, and any agent it hands work to, is told the date.
    pub(super) date: bool,
    /// How many runs of it go at once.
    pub(super) at_once: usize,
}

impl JobFlags<'_> {
    fn overrides(&self) -> JobOverrides {
        let mut over = JobOverrides::default().sampling(self.sampling.params(self.extra_body));
        if let Some(name) = self.provider {
            over = over.provider(name);
        }
        if let Some(most) = self.sampling.max_tokens {
            over = over.max_tokens(most);
        }
        if let Some(most) = self.max_rounds {
            over = over.max_rounds(most);
        }
        // The flags exclude each other.
        if let Some(file) = self.schema {
            over = over.schema(file);
        }
        if let Some(file) = self.tools {
            over = over.proposals(file);
        }
        over
    }
}

/// A job as its flags and the configuration describe it, not started yet.
pub(super) struct Described {
    pub(super) setup: JobSetup,
    /// Where the command keeps its sessions.
    pub(super) db_path: String,
    /// Where the configuration has records written.
    pub(super) record: Option<PathBuf>,
    /// The providers the configuration has.
    pub(super) providers: Vec<ProviderInfo>,
    /// Why no provider was found, when the configuration has none.
    pub(super) no_provider: Option<CliError>,
}

/// A job a command has started.
pub(super) struct Started {
    pub(super) job: Job,
    /// Where the command keeps its sessions.
    pub(super) db_path: String,
    /// Where the configuration has records written.
    pub(super) record: Option<PathBuf>,
}

impl Started {
    /// Stops the job's runtime once its last run is over.
    pub(super) async fn stop(self) -> Result<(), CliError> {
        Ok(self.job.shutdown(LONGEST_COUNT).await.stopped?)
    }
}

/// Reads the configuration and sets up the job the flags describe.
pub(super) fn set_up(
    flags: &JobFlags<'_>,
    source: ConfigSource<'_>,
    trust: &TrustArgs,
) -> Result<Described, CliError> {
    let (mut config, folder, file) = CliRuntime::load_config(source)?;
    // What is wrong with the job itself is said first, so this waits until
    // the start has failed for want of a provider.
    let no_provider = if config.providers.is_empty() {
        crate::cli::first_run::provider_from_environment(&mut config).err()
    } else {
        None
    };
    let db_path = resolve_db_path(source.explicit, &config);
    let facts = FactStoreConfig::shared(&config, source.explicit.map(PathBuf::as_path));
    let record = config.cli.as_ref().and_then(|cli| cli.record.as_deref());
    let record = record.map(|path| folder.join(path));
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    let chatgpt = config
        .providers
        .values()
        .any(|provider| provider.provider_type.eq_ignore_ascii_case("chatgpt"))
        .then(crate::cli::chatgpt_app)
        .transpose()?;

    let providers = config.provider_infos();
    let workspace = trust.workspace.as_deref().unwrap_or(Path::new("."));
    let mut setup = JobSetup::new(config, flags.name, workspace)
        .overriding(flags.overrides())
        .at_once(flags.at_once)
        // The command does what `approval = "auto"` says.
        .follow_auto()
        .approval(trust.approval)
        .telling_the_date(flags.date)
        .telling_project_facts(flags.memory)
        .made_by(flags.command)
        .building(move |builder| {
            #[cfg(any(feature = "tls-ring", feature = "fips"))]
            let builder = match &chatgpt {
                Some(app) => builder.chatgpt(app.clone()),
                None => builder,
            };
            builder.drain_on_sigterm()
        });
    for path in crate::cli::own_files::of(&db_path, facts.file()) {
        setup = setup.own_files(path);
    }
    setup = match (source.explicit, file) {
        // Closed to the tools: it was named for this run.
        (Some(_), Some(file)) => setup.settings_file(file),
        (None, Some(file)) => setup.found_in(file),
        (_, None) => setup,
    };

    Ok(Described {
        setup,
        db_path,
        record,
        providers,
        no_provider,
    })
}

/// Reads the configuration and starts the job the flags describe.
pub(super) async fn start(
    flags: &JobFlags<'_>,
    source: ConfigSource<'_>,
    trust: &TrustArgs,
) -> Result<Started, CliError> {
    let Described {
        setup,
        db_path,
        record,
        no_provider,
        ..
    } = set_up(flags, source, trust)?;
    let job = Job::start(setup)
        .await
        .map_err(|error| did_not_start(error, no_provider))?;
    has_started(&job.facts());
    Ok(Started {
        job,
        db_path,
        record,
    })
}

/// What to tell a person whose job did not start.
pub(super) fn did_not_start(error: JobError, no_provider: Option<CliError>) -> CliError {
    match (error.kind, no_provider) {
        (JobErrorKind::Engine(_), Some(no_provider)) => no_provider,
        (kind, _) => kind.into(),
    }
}

/// Says that a job has started, to whoever has to know.
pub(super) fn has_started(facts: &JobFacts) {
    // With `Type=notify`, systemd holds `systemctl start` open until this
    // arrives. A no-op when nothing set $NOTIFY_SOCKET.
    crate::introspection::sd_notify::notify_ready();
    warn_of_left_out(&facts.instructions_left_out);
}
