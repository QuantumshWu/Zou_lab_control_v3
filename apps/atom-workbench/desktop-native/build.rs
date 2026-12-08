//! The same icon and manifest that v3 builds.
use std::{path::PathBuf,process::Command};
fn main(){
    let manifest_dir=PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=ATOM_V3_SOURCE_ROOT");
    println!("cargo:rerun-if-env-changed=ATOM_V3_ICON_SOURCE");
    let root=std::env::var_os("ATOM_V3_SOURCE_ROOT").map(PathBuf::from).unwrap_or_else(||{
        let output=Command::new("git").current_dir(&manifest_dir).args(["rev-parse","--path-format=absolute","--git-common-dir"]).output().expect("locate current shared v3 source");
        assert!(output.status.success(),"Set ATOM_V3_SOURCE_ROOT to the v3 source checkout");
        PathBuf::from(String::from_utf8(output.stdout).unwrap().trim()).parent().unwrap().to_owned()
    });
    let manifest=root.join("crates/zlc-launch/launch.manifest");println!("cargo:rerun-if-changed={}",manifest.display());
    let icon=std::env::var_os("ATOM_V3_ICON_SOURCE").map(PathBuf::from).unwrap_or_else(||root.join("crates/zlc-desktop/assets/zlc.ico"));
    println!("cargo:rerun-if-changed={}",icon.display());println!("cargo:rustc-env=ATOM_V3_ICON_FILE={}",icon.display());
    zlc_resources::embed_icon(&std::fs::read(icon).expect("current v3 product icon"),Some(&std::fs::read(manifest).expect("shared desktop manifest")));
}
