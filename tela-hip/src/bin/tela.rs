//! Studio discovers this name as bin/tela.exe. Share the exact same runner.
#[path = "tela_image.rs"]
mod engine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    engine::main()
}
