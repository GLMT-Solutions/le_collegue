use inferum::blocking::Client;
use inferum::{Model, Price, Provider};

use crate::{Llm, LlmError};

/// Which model to use, and what it costs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// Who runs the model.
    pub provider: Provider,
    /// The model.
    pub model: String,
    /// What it costs, if it is known.
    pub price: Option<Price>,
}

impl Settings {
    /// A model of a provider, at its [published](Price::of) price.
    pub fn new(provider: Provider, model: impl Into<String>) -> Self {
        let model = model.into();
        Self {
            provider,
            price: Price::of(provider, &model),
            model,
        }
    }

    /// Reads them from the environment:
    ///
    /// - `LLM_PROVIDER`: `mistral` (default), `openai` or `anthropic`;
    /// - `LLM_MODEL`: a model of this provider, instead of its default one;
    /// - `LLM_INPUT_PRICE` and `LLM_OUTPUT_PRICE`: dollars per million tokens,
    ///   instead of the published price.
    ///
    /// This does not read `.env` files: a program that wants to must load them
    /// first, as `examples/agent.rs` does.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::UnknownProvider`], [`LlmError::InvalidPrice`] or
    /// [`LlmError::IncompletePrice`].
    pub fn from_env() -> Result<Self, LlmError> {
        Self::from_variables(|name| std::env::var(name).ok())
    }

    fn from_variables(variable: impl Fn(&str) -> Option<String>) -> Result<Self, LlmError> {
        let variable = |name| variable(name).filter(|value| !value.is_empty());
        let provider = match variable("LLM_PROVIDER") {
            Some(name) => name
                .parse()
                .map_err(|_| LlmError::UnknownProvider(name.clone()))?,
            None => Provider::Mistral,
        };
        let model = variable("LLM_MODEL").unwrap_or_else(|| provider.default_model().into());
        let mut settings = Self::new(provider, model);
        match (variable("LLM_INPUT_PRICE"), variable("LLM_OUTPUT_PRICE")) {
            (None, None) => {}
            (Some(input), Some(output)) => {
                settings.price = Some(Price::flat(rate(&input)?, rate(&output)?));
            }
            _ => return Err(LlmError::IncompletePrice),
        }
        Ok(settings)
    }

    /// Identifies the model among those of all providers, such as `openai/gpt-6-luna`.
    pub fn id(&self) -> String {
        format!("{}/{}", self.provider, self.model)
    }

    /// The name of the model for humans, or its identifier if it has none here.
    pub fn name(&self) -> &str {
        let mut models = self.provider.models().iter();
        let known = models.find(|(model, _)| *model == self.model);
        known.map_or(&self.model, |(_, name)| name)
    }

    /// The other models that can be used: those of the providers whose API key is in the
    /// environment.
    pub fn others(&self) -> Vec<Self> {
        self.others_with(|name| std::env::var(name).ok())
    }

    fn others_with(&self, variable: impl Fn(&str) -> Option<String>) -> Vec<Self> {
        let has_key = |provider: &Provider| {
            variable(provider.key_variable()).is_some_and(|key| !key.trim().is_empty())
        };
        let models = Provider::ALL
            .iter()
            .copied()
            .filter(has_key)
            .flat_map(|it| {
                let models = it.models().iter();
                models.map(move |(model, _)| Self::new(it, *model))
            });
        models.filter(|other| other.id() != self.id()).collect()
    }

    /// Connects to the provider, with the API key from its environment variable.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::MissingApiKey`] if the key is missing, or
    /// [`LlmError::Transport`] if TLS can't be set up.
    pub fn connect(&self) -> Result<Box<dyn Llm>, LlmError> {
        let variable = self.provider.key_variable();
        let key = std::env::var(variable).unwrap_or_default();
        if key.trim().is_empty() {
            return Err(LlmError::MissingApiKey(variable));
        }
        let model = Model::new(self.provider, &self.model);
        let client =
            Client::new(model, key.trim()).map_err(|error| LlmError::Transport(error.into()))?;
        Ok(Box::new(client))
    }
}

/// Connects to the provider described by the environment, see
/// [`Settings::from_env`]. `MISTRAL_API_KEY`, `OPENAI_API_KEY` or
/// `ANTHROPIC_API_KEY` is the provider's API key.
///
/// # Errors
///
/// Any error of [`Settings::from_env`] or [`Settings::connect`].
pub fn from_env() -> Result<Box<dyn Llm>, LlmError> {
    Settings::from_env()?.connect()
}

/// Reads dollars per million tokens, such as `0.15`.
fn rate(text: &str) -> Result<u64, LlmError> {
    let invalid = || LlmError::InvalidPrice(text.into());
    let dollars: f64 = text.trim().parse().map_err(|_| invalid())?;
    if !(0.0..=1_000_000.0).contains(&dollars) {
        return Err(invalid());
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // In range.
    Ok((dollars * 1_000.0).round() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_are_read_in_dollars() {
        assert_eq!(rate("0.15").unwrap(), 150);
        assert_eq!(rate("2").unwrap(), 2_000);
        for invalid in ["", "free", "-1", "NaN", "inf"] {
            assert!(rate(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn the_environment_chooses_the_model_and_its_price() {
        let with = |variables: &[(&str, &str)]| {
            Settings::from_variables(|name| {
                let found = variables.iter().find(|(known, _)| *known == name);
                found.map(|(_, value)| (*value).to_owned())
            })
        };
        assert_eq!(with(&[]).unwrap().provider, Provider::Mistral);
        assert!(matches!(
            with(&[("LLM_PROVIDER", "skynet")]),
            Err(LlmError::UnknownProvider(name)) if name == "skynet"
        ));
        let settings = with(&[("LLM_PROVIDER", "openai")]).unwrap();
        assert_eq!(settings.model, Provider::OpenAi.default_model());
        assert!(settings.price.is_some());

        let unknown = ("LLM_MODEL", "mine");
        assert_eq!(with(&[unknown]).unwrap().price, None);
        let (input, output) = (("LLM_INPUT_PRICE", "0.2"), ("LLM_OUTPUT_PRICE", "1"));
        let settings = with(&[unknown, input, output]).unwrap();
        assert_eq!(settings.price, Some(Price::flat(200, 1_000)));
        let error = with(&[unknown, input]).unwrap_err();
        assert!(matches!(error, LlmError::IncompletePrice));
    }

    #[test]
    fn models_of_providers_without_a_key_are_left_out() {
        let settings = Settings::new(Provider::OpenAi, "gpt-6-luna");
        assert_eq!(settings.name(), "GPT-6 Luna");
        assert_eq!(Settings::new(Provider::OpenAi, "mine").name(), "mine");
        let others = settings.others_with(|name| match name {
            "OPENAI_API_KEY" | "ANTHROPIC_API_KEY" => Some("key".into()),
            _ => Some(" ".into()),
        });
        let ids: Vec<_> = others.iter().map(Settings::id).collect();
        assert!(ids.contains(&"openai/gpt-6.2-sol".into()));
        assert!(ids.contains(&"anthropic/claude-sonnet-5-6".into()));
        assert!(!ids.contains(&settings.id()));
        assert!(!ids.iter().any(|id| id.starts_with("mistral/")));
        assert_eq!(ids.len(), 7);
    }
}
