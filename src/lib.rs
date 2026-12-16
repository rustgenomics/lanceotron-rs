pub mod bigwig;
pub mod blas;
pub mod fragments;
pub mod metal;
pub mod model;
pub mod peaks;
pub mod pipeline;
pub mod weights;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum LtronError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid BigWig file: {0}")]
    InvalidBigWig(String),
    #[error("invalid weights file: {0}")]
    InvalidWeights(String),
    #[error("invalid BED/fragments input: {0}")]
    InvalidInput(String),
}

pub type Result<T> = std::result::Result<T, LtronError>;
