use xl_view::decode::SUPPORTED_EXTENSIONS;

const PACKAGERS: [&str; 3] = [
    include_str!("../packaging/linux/Packager.toml"),
    include_str!("../packaging/windows/Packager.toml"),
    include_str!("../packaging/macos/Packager.toml"),
];

#[test]
fn packages_register_every_supported_format() {
    for packager in PACKAGERS {
        for extension in SUPPORTED_EXTENSIONS {
            assert!(
                packager.contains(&format!("\"{extension}\"")),
                "{extension}"
            );
        }
    }
    // The files that Linux desktops read repeat the MIME types.
    let desktop = include_str!("../packaging/linux/io.github.andrinbr.xl-view.desktop");
    let metainfo = include_str!("../packaging/linux/io.github.andrinbr.xl-view.metainfo.xml");
    let mime_types = |packager: &'static str| {
        let fields = packager.split("mime-type = \"").skip(1);
        fields.map(|field| field.split('"').next().unwrap())
    };
    assert!(mime_types(PACKAGERS[0]).eq(mime_types(PACKAGERS[1])));
    for mime_type in mime_types(PACKAGERS[0]) {
        assert!(desktop.contains(&format!("{mime_type};")), "{mime_type}");
        assert!(
            metainfo.contains(&format!("<mediatype>{mime_type}</mediatype>")),
            "{mime_type}"
        );
    }
}
