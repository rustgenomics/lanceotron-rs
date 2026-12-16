fn main() {
    println!("cargo:rerun-if-changed=src/metal_cnn.m");

    #[cfg(target_os = "macos")]
    {
        if std::env::var_os("CARGO_FEATURE_PORTABLE_GEMM").is_none() {
            cc::Build::new()
                .file("src/metal_cnn.m")
                .flag("-fobjc-arc")
                .flag("-O3")
                .compile("ltron_metal_cnn");

            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
            println!("cargo:rustc-link-lib=framework=MetalPerformanceShadersGraph");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }
    }
}
