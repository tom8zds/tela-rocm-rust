//! TPES raw transfers and production staging. Run on an idle GPU.
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut device, mut mib) = (0, 256);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--device" => {
                device = args
                    .next()
                    .ok_or("missing device ordinal")?
                    .parse()
                    .map_err(|_| "invalid device")?
            }
            "--mib" => {
                mib = args
                    .next()
                    .ok_or("missing MiB")?
                    .parse()
                    .map_err(|_| "invalid MiB")?
            }
            "-h" | "--help" => {
                println!("bw-test [--device 0] [--mib 256]  (4..1024 MiB)");
                return Ok(());
            }
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    println!("{}", tela_hip::transfer_probe::run(device, mib)?);
    Ok(())
}
