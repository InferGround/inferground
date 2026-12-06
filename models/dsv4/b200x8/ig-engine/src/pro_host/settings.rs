//! Switches of the serving process. `inferground serve` installs the
//! values its switch table derives from the scheduler keys once, before the batcher
//! starts, so the serving process does not depend on its environment; a variable the
//! table does not set is read from the environment, as under ig-pro-serve and in the
//! worker processes (which install nothing and get the table through their environment).
use std::collections::BTreeMap;
use std::sync::OnceLock;

static INSTALLED: OnceLock<BTreeMap<String, String>> = OnceLock::new();

/// Install the serving process's switch values (once; again only with the same values).
pub fn install(values: BTreeMap<String, String>) -> Result<(), String> {
    match INSTALLED.set(values) {
        Ok(()) => Ok(()),
        Err(values) if INSTALLED.get() == Some(&values) => Ok(()),
        Err(_) => Err("the serving switches were already installed with other values".into()),
    }
}

/// `name`'s installed value, else its environment value.
pub fn var(name: &str) -> Option<String> {
    INSTALLED.get().and_then(|values| values.get(name).cloned()).or_else(|| std::env::var(name).ok())
}

/// Whether `name` is `"1"` (see [`var`]).
pub fn on(name: &str) -> bool {
    var(name).as_deref() == Some("1")
}

#[cfg(test)]
mod tests {
    #[test]
    fn installed_values_win_and_the_environment_fills_in() {
        // One process-wide table: this test is the only one that installs it.
        std::env::set_var("IG_SETTINGS_TEST_ONLY_ENV", "7");
        std::env::set_var("IG_SETTINGS_TEST_BOTH", "env");
        let values = super::BTreeMap::from([("IG_SETTINGS_TEST_BOTH".to_string(), "table".to_string()),
                                            ("IG_SETTINGS_TEST_ON".to_string(), "1".to_string())]);
        super::install(values.clone()).unwrap();
        super::install(values).unwrap();
        assert!(super::install(Default::default()).is_err());
        assert_eq!(super::var("IG_SETTINGS_TEST_BOTH").as_deref(), Some("table"));
        assert_eq!(super::var("IG_SETTINGS_TEST_ONLY_ENV").as_deref(), Some("7"));
        assert!(super::on("IG_SETTINGS_TEST_ON") && !super::on("IG_SETTINGS_TEST_ABSENT"));
    }
}
