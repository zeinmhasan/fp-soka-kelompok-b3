# Draf Strategy card — B-3

**Nama algoritma (usulan):** Ballast-Weighing Task Identification + Bayesian Inversion + Simulated Annealing
**Kategori:** Hybrid

## Ide utama algoritma
Durasi aktual task tidak diketahui, tetapi evaluator menghitung fitness dengan rumus yang diketahui
persis (makespan, cost, imbalance, SLA, penalty). Karena itu kami "menimbang" durasi task satu per satu.
Jadwal dasar dibuat supaya satu VM SMALL (VM paling lambat, disebut VM timbangan) diberi pemberat
sampai jelas menjadi VM penentu makespan, dan satu VM dikosongkan supaya beban minimum tetap 0.
Probe untuk task i adalah jadwal dasar ditambah task i yang dipindah ke ujung antrean VM timbangan.
Selisih fitness antara probe dan jadwal dasar hampir seluruhnya berasal dari durasi task i.
Durasi dihitung balik (inversi) dengan simulator kami sendiri, yang rumusnya identik dengan evaluator.
Simulated annealing (SA) lalu dijalankan di surrogate yang memakai durasi hasil timbangan.
Task yang hanya muat di VM yang lebih besar (karena RAM) ditimbang di VM MEDIUM atau LARGE dengan
pemberat yang sudah ditimbang. Untuk VM 2-core, pemberat diatur supaya kedua core selesai hampir
bersamaan.

## Pemakaian evaluation budget & surrogate
- 1 FE untuk jadwal awal: SA di atas estimasi yang dikoreksi dengan tabel calibration.json.
- Sekitar n FE per putaran timbangan, yaitu 1 probe per task dan 1 FE per jadwal dasar. Task besar
  ditimbang lebih dulu.
- Sebelum checkpoint 10%, 25%, dan 50% budget tercapai, informasi yang sudah ada dioptimasi dan
  dievaluasi (1 FE), supaya Efficiency tetap bagus walaupun penimbangan belum selesai.
- Putaran timbangan tambahan (maksimal 2) memakai VM timbangan lain supaya galat pembulatan
  independen. Putaran ini hanya dijalankan bila sisa FE cukup dan SA final masih mendapat minimal
  45% jatah CPU, dengan memperhitungkan wall time evaluator.
- Inversi berupa kuadrat terkecil Bayesian: prior estimasi, dengan varians galat pembulatan
  4 angka penting. Task yang sinyalnya di bawah resolusi evaluator otomatis kembali ke prior.
  Langkah yang memperbesar total galat dibatalkan setengahnya, dan observasi outlier
  (residual > 8 sigma) dibuang.
- SA final tidak memakai FE. Hasilnya dievaluasi 1 kali. Bila lebih buruk dari solusi terbaik yang
  pernah dievaluasi, solusi terbaik itu yang dikirim.
- Total FE yang dipakai sekitar 2n–3n. Batasnya adalah waktu, bukan FE.

## Penanganan deadline, cost cap, RAM
- RAM: semua move (SA, pemberat, probe) hanya ke VM di eligible_vms(i).
- Cost cap dan deadline global: penalty dihitung di surrogate dengan rumus yang sama seperti evaluator.
- Deadline per task: urutan antrean awal EDD. SA juga boleh menunda task yang terlambat ke ujung antrean.
  Bobot SLA di objective SA dikali 2,5. Dari eksperimen di public instance, Compliance naik tanpa
  menurunkan Quality.

## Deklarasi AI
(Isi dengan jujur. Contoh: "Menulis kode: Claude Code membantu merancang dan menulis solver serta
script eksperimen; kami menjalankan eksperimen, memeriksa hasil, dan memahami setiap bagian kode.")
