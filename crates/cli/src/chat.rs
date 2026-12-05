//! Qwen4 chat prompt (the HF template for one user turn, without tools).

/// Reasoning effort levels of the Qwen4 template.
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum Effort {
    Off,
    Low,
    High,
    Xhigh,
}

impl Effort {
    fn name(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::High => "high",
            Effort::Xhigh => "xhigh",
        }
    }
}

/// `<|im_start|>system … user … assistant\n<think>` as `apply_chat_template` renders it.
pub fn prompt(user: &str, effort: Effort) -> String {
    let think_close = if matches!(effort, Effort::Off) { "</think>" } else { "" };
    format!(
        "<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>{think_close}",
        effort.name()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_hf_template() {
        assert_eq!(
            prompt("Hi", Effort::Off),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }
}
