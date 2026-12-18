use birefnet::{device::select_device, model::BiRefNet, weights::{BiRefNetWeightLoading, HfHubFetcher, ManagedModel}};
use burn::module::Module;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = select_device("flex")?;
    let m = ManagedModel::from_pretrained("General-Lite")?;
    let model = BiRefNet::from_managed(&m, &HfHubFetcher::new()?, &dev)?;
    model.save_file("/var/cache/models/general_lite")?;
    println!("Saved /var/cache/models/general_lite.bpk");
    Ok(())
}
