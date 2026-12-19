//! Shared support for GPU unit tests, which exist only in the binary crate.

pub(super) fn request_native_test_gpu(
    required_features: wgpu::Features,
    requirement: &str,
) -> (wgpu::Device, wgpu::Queue) {
    let instance = super::create_instance(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .unwrap_or_else(|error| panic!("{requirement}: {error}"));
    let mut device_descriptor = wgpu::DeviceDescriptor::default();
    device_descriptor.required_features |= required_features;
    pollster::block_on(adapter.request_device(&device_descriptor))
        .unwrap_or_else(|error| panic!("failed to create device for {requirement}: {error}"))
}
