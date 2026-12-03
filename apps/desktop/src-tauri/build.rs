fn main() {
    println!("cargo:rerun-if-env-changed=DATAFORGE_MINISIGN_PUBKEY");
    if std::env::var("PROFILE").as_deref() == Ok("release") {
        assert!(
            std::env::var("DATAFORGE_MINISIGN_PUBKEY")
                .is_ok_and(|key| !key.trim().is_empty()),
            "release builds require DATAFORGE_MINISIGN_PUBKEY for trusted updates"
        );
    }
    tauri_build::build()
}
