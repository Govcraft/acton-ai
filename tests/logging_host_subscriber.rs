//! A host that installed its own tracing subscriber is left alone.
//!
//! In a file of its own because the subscriber is process-wide: every test
//! binary is a process, and this one may set it without touching another
//! suite.

use acton_ai::logging::{init_and_store_logging, init_journald_logging, LoggingConfig};

#[test]
fn a_subscriber_the_host_installed_is_not_a_failure() {
    tracing::subscriber::set_global_default(tracing_subscriber::registry())
        .expect("nothing has installed a subscriber in this process yet");

    // Not an error, which the launch used to print to stderr as a warning,
    // and nothing installed over the host's choice.
    let config = LoggingConfig::default();
    assert_eq!(init_journald_logging(&config), Ok(false));
    assert_eq!(init_and_store_logging(&config), Ok(false));
}
