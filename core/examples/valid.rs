fn main() {
    for p in std::env::args().skip(1) {
        let img = fitstack_core::fits::read_fits(std::path::Path::new(&p)).unwrap();
        let v = fitstack_core::pipeline::valid_rect(&img.data, img.w, img.h, img.planes);
        println!("{}x{} {:?}  {}", img.w, img.h, v, p.rsplit('/').next().unwrap());
    }
}
