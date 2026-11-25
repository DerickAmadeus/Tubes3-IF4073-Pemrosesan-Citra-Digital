# Segmentasi Citra dengan Deteksi Tepi, Split and Merge, dan Deep Learning

Tugas 3 IF4073 Pemrosesan Citra Digital, Semester I 2026/2027 — Kelompok 17

| NIM      | Nama                        |
|----------|-----------------------------|
| 18223064 | Ahmad Evander Ruizhi Xavier |
| 18223090 | Derick Amadeus Budiono      |

## Deskripsi Singkat

Program ini adalah aplikasi GUI MATLAB untuk melakukan segmentasi citra dengan tiga pendekatan dalam satu antarmuka:

1. **Segmentasi objek berdasarkan deteksi tepi.** Operator Roberts, Prewitt, Sobel, Laplace, dan Laplacian of Gaussian (LoG) diimplementasikan sendiri melalui konvolusi kernel, sedangkan Canny memakai fungsi bawaan MATLAB. Peta tepi kemudian dibinerisasi (Otsu, persentil, atau ambang manual), diperbaiki dengan operasi morfologi (closing, hole filling, opening), dan disaring berdasarkan luas komponen terhubung untuk memisahkan objek utama dari latar belakang.
2. **Segmentasi klasik split and merge.** Citra dipecah secara rekursif menjadi struktur quadtree menggunakan predikat homogenitas berbasis standar deviasi intensitas, lalu region bertetangga yang homogen digabungkan menggunakan struktur disjoint set union.
3. **Semantic segmentation berbasis deep learning.** Dua model CNN, yaitu U-Net++ dan DeepLabV3+ dengan encoder ResNet34 pretrained ImageNet, di-fine-tune pada dataset CamVid untuk memetakan setiap piksel ke dalam 11 kelas (Sky, Building, Pole, Road, Pavement, Tree, SignSymbol, Fence, Car, Pedestrian, Bicyclist). Pelatihan dilakukan di Python (PyTorch), lalu model diekspor ke format ONNX sehingga inferensi dan evaluasi berjalan langsung di dalam GUI MATLAB tanpa memanggil Python.

Pengujian deteksi tepi dan split and merge menggunakan 8 citra BSDS500, sedangkan semantic segmentation diuji pada 140 citra test set CamVid.

## Struktur Repositori

```
app/
  main.m                         GUI utama (titik masuk program)
src/
  edge_detection/
    edge_detector.m              Operator Roberts, Prewitt, Sobel, Laplace, LoG, Canny
    segment_object_edge.m        Thresholding, morfologi, dan masking objek
  split_merge/
    split_merge.m                Fungsi utama split and merge
    split_quadtree.m             Tahap split (quadtree rekursif)
    merge_regions.m              Tahap merge (disjoint set union)
  deep_learning/
    python/                      Dataset, pelatihan, evaluasi, dan ekspor ONNX
      dataset.py                 Loader CamVid, pemetaan 32 -> 11 kelas, split 60/20/20
      model.py                   Pembentukan arsitektur (segmentation_models_pytorch)
      train_unetpp.py            Pelatihan U-Net++
      train_deeplab.py           Pelatihan DeepLabV3+
      eval.py                    Evaluasi model di Python
      export_onnx.py             Ekspor bobot .pth ke .onnx
    matlab/
      setup_onnx_model.m         Memuat model ONNX ke MATLAB
      onnx_patches/onnxResize.m  Implementasi operator Resize bilinear (align_corners)
      predict_semantic.m         Inferensi satu citra
      rgb_to_camvid11.m          Konversi label warna CamVid ke indeks 11 kelas
      test_dl_pipeline.m         Evaluasi seluruh test set di MATLAB
  models/                        Bobot model (.pth) dan model ONNX (.onnx)
  results_dl/                    Kurva pelatihan dan contoh hasil semantic segmentation
datasets/
  BSDS500_Tugas3_Test_8/         8 citra uji BSDS500
  CamVid/                        701 citra CamVid, label, dan split_60_20_20.json
docs/                            Spesifikasi tugas
```

## Dependensi

### MATLAB (wajib, untuk menjalankan GUI)

- MATLAB R2023b atau lebih baru (dikembangkan dan diuji pada R2026a). Versi yang lebih lama memakai `importONNXNetwork` sebagai alternatif, tetapi belum diuji.
- Image Processing Toolbox
- Deep Learning Toolbox
- Deep Learning Toolbox Converter for ONNX Model Format (dipasang melalui Add-On Explorer)

### Python (opsional, hanya untuk melatih ulang model)

Python tidak diperlukan untuk menjalankan GUI karena model ONNX hasil pelatihan sudah tersedia di `src/models/`. Python hanya dibutuhkan untuk melatih ulang, mengevaluasi di Python, atau mengekspor ulang model.

- Python 3.11
- `torch`, `torchvision`
- `segmentation-models-pytorch` (dikembangkan dengan versi 0.6.0)
- `numpy`, `pillow`, `matplotlib`
- `onnx` (untuk ekspor ONNX)

```bash
pip install torch torchvision segmentation-models-pytorch numpy pillow matplotlib onnx
```

## Dataset

Kedua dataset sudah disertakan di folder `datasets/`, sehingga tidak perlu diunduh lagi.

- **BSDS500 (8 citra uji)** dari data tugas, di `datasets/BSDS500_Tugas3_Test_8/bsds500_test_8/`.
- **CamVid**, 701 citra beresolusi 720 × 960 beserta label pikselnya, di `datasets/CamVid/CamVid_RGB/` dan `datasets/CamVid/CamVid_Label/`. Sumber asli: https://www.kaggle.com/datasets/carlolepelaars/camvid

Pembagian data train/validation/test (421/140/140 citra, rasio 60/20/20, seed 42) disimpan di `datasets/CamVid/split_60_20_20.json`. Berkas yang sama dibaca oleh skrip Python dan MATLAB, sehingga pengujian di GUI memakai citra uji yang sama dengan evaluasi di Python.

## Cara Menjalankan

### 1. Menjalankan GUI

1. Buka MATLAB, lalu jadikan folder `app/` sebagai *current folder*.
2. Jalankan:

   ```matlab
   main
   ```

   GUI otomatis menambahkan seluruh folder `src/` ke path MATLAB.
3. Pilih metode pada panel **Metode Segmentasi**:
   - **Split and Merge**: atur *Threshold Std. Deviasi* dan dimensi blok minimum. Centang *Gunakan Mode Warna Acak* untuk menampilkan setiap region dengan warna berbeda.
   - **Edge Detection**: pilih operator (Sobel, Prewitt, Roberts, Laplace, LoG, Canny), varian kernel Laplace atau kernel kustom 3 × 3, nilai sigma (LoG/Canny), metode thresholding (Otsu, Percentile, Manual), radius elemen penstruktur, dan luas area minimum.
   - **Semantic Segmentation (Deep Learning)**: pilih model U-Net++ (ResNet34) atau DeepLabV3+ (ResNet34). Daftar citra hanya berisi citra test set CamVid.
4. Pilih citra pada daftar **File**, klik **Muat Citra**, lalu klik **Proses Segmentasi**.
5. Hasil ditampilkan pada panel kanan beserta tabel metriknya:
   - Edge detection: peta tepi, mask hasil morfologi, objek tersegmentasi, serta luas dan persentase area objek.
   - Split and merge: hasil tahap split dan merge, jumlah blok, dan jumlah region.
   - Semantic segmentation: citra asli, ground truth, dan prediksi model, beserta pixel accuracy, mIoU, IoU per kelas, dan waktu inferensi.
6. Pada mode semantic segmentation, tombol **Evaluasi Model** menjalankan evaluasi pada test set (140 citra) atau seluruh dataset (701 citra), lalu menampilkan grafik IoU per kelas dan confusion matrix.

Setiap gambar hasil dapat disimpan melalui ikon export pada toolbar sumbu gambar.

Catatan: model ONNX dimuat saat pertama kali dipilih (sekitar 20 detik) dan disimpan di memori selama GUI terbuka. Saat dimuat, MATLAB membuat folder package `+camvid_*` di `src/deep_learning/matlab/`. Folder ini dibuat ulang secara otomatis dan tidak perlu disunting.

### 2. Evaluasi test set di MATLAB tanpa GUI

```matlab
run('src/deep_learning/matlab/test_dl_pipeline.m')
```

Skrip ini mengevaluasi kedua model pada 140 citra test set, mencetak pixel accuracy, mIoU, IoU per kelas, dan rata-rata waktu inferensi, lalu menyimpan contoh hasil di `src/results_dl/matlab_samples/`.

### 3. Melatih ulang model (opsional, Python)

Seluruh perintah dijalankan dari folder `src/deep_learning/python/`:

```bash
cd src/deep_learning/python

# Pelatihan (35 epoch, bobot terbaik disimpan ke src/models/*.pth,
# kurva pelatihan disimpan ke src/results_dl/)
python train_unetpp.py
python train_deeplab.py

# Evaluasi di Python pada test set (--model: all | unetpp | deeplab)
python eval.py --model all

# Ekspor bobot .pth ke .onnx agar dapat dipakai oleh GUI MATLAB
python export_onnx.py --model all
```
