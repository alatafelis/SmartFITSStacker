// Windows: put the icon into the exe (Explorer, taskbar) with windres.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=assets/fitstack.ico");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let ico = dir.join("assets").join("fitstack.ico");
    let rc = out.join("icon.rc");
    std::fs::write(&rc, format!("1 ICON \"{}\"\n", ico.display().to_string().replace('\\', "/"))).unwrap();
    let obj = out.join("icon.o");
    let windres = env::var("WINDRES").unwrap_or_else(|_| {
        if cfg!(windows) { "windres".into() } else { "x86_64-w64-mingw32-windres".into() }
    });
    let st = Command::new(&windres)
        .args(["-O", "coff", "-i"]).arg(&rc).arg("-o").arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("{windres}: {e}"));
    assert!(st.success(), "windres failed");
    println!("cargo:rustc-link-arg-bins={}", obj.display());
}
