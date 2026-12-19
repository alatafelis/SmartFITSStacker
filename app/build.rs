// Windows: put the icon into the exe (Explorer, taskbar) with windres.
use std::{env, path::PathBuf, process::Command};

fn main() {
    core_hash();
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

/// Hash of the core sources (SFS_CORE_HASH): the analysis cache is valid only for the code that
/// wrote it, also between releases with the same version number.
fn core_hash() {
    let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("..").join("core").join("src");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect())
        .unwrap_or_default();
    files.sort();
    let mut h: u64 = 0xcbf29ce484222325;
    for f in &files {
        let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        println!("cargo:rerun-if-changed={}", f.display());
        // line endings normalised: a Windows checkout gives the same hash
        let text = std::fs::read(f).unwrap_or_default();
        for &b in name.as_bytes().iter().chain(text.iter().filter(|&&b| b != b'\r')) {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rustc-env=SFS_CORE_HASH={h:016x}");
}
