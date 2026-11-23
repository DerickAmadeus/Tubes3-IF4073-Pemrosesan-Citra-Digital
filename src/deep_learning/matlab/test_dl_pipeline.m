%% TEST_DL_PIPELINE
% Pengujian end-to-end di MATLAB dengan perbandingan langsung terhadap Ground Truth.
% Mendukung pemrosesan seluruh citra uji (PROCESS_ALL = true) dan hanya mengembalikan
% 5 sampel visual perbandingan agar tidak memenuhi memori/disk.

clc; clear; close all;

%% ==================== KONFIGURASI PENGUJIAN ====================
PROCESS_ALL         = true;   % true = proses semua citra | false = proses 5 sampel saja
USE_TEST_SPLIT_ONLY = true;   % true = hanya 20% test set (split_60_20_20.json) | false = semua 701 citra
NUM_SAMPLES         = 5;      % Jumlah sampel gambar perbandingan yang disimpan & ditampilkan
%% ===============================================================

base_dir    = fileparts(mfilename('fullpath'));
models_dir  = fullfile(base_dir, '..', '..', 'models');
results_dir = fullfile(base_dir, '..', '..', 'results_dl');
samples_dir = fullfile(results_dir, 'matlab_samples');
if ~isfolder(samples_dir), mkdir(samples_dir); end

%% 1. Muat Kedua Model ONNX
fprintf('=== 1. MEMUAT MODEL ONNX ===\n');
nets = setup_onnx_model(models_dir);

%% 2. Deteksi Folder Citra, Label Ground Truth, & Split JSON
dataset_root = fullfile(base_dir, '..', '..', '..', 'datasets', 'CamVid');
raw_candidates   = {fullfile(dataset_root, 'CamVid_RGB'), fullfile(dataset_root, 'CamVid_Raw'), fullfile(dataset_root, '701_StillsRaw_full')};
label_candidates = {fullfile(dataset_root, 'CamVid_Label'), fullfile(dataset_root, 'CamVid_Labels'), fullfile(dataset_root, 'LabeledApproved_full')};
raw_dir = ''; label_dir = '';
for k = 1:numel(raw_candidates)
    if isfolder(raw_candidates{k}), raw_dir = raw_candidates{k}; break; end
end
for k = 1:numel(label_candidates)
    if isfolder(label_candidates{k}), label_dir = label_candidates{k}; break; end
end
if isempty(raw_dir) || isempty(label_dir)
    error('Folder dataset CamVid (Raw / Labels) tidak ditemukan di: %s', dataset_root);
end

% Pasangkan seluruh citra dengan file labelnya
all_imgs = dir(fullfile(raw_dir, '*.png'));
pairs = struct('name', {}, 'img_path', {}, 'lbl_path', {});
for i = 1:numel(all_imgs)
    [~, stem, ext] = fileparts(all_imgs(i).name);
    lbl_1 = fullfile(label_dir, [stem '_L' ext]);
    lbl_2 = fullfile(label_dir, [stem ext]);
    if isfile(lbl_1)
        pairs(end+1) = struct('name', all_imgs(i).name, 'img_path', fullfile(raw_dir, all_imgs(i).name), 'lbl_path', lbl_1); %#ok<SAGROW>
    elseif isfile(lbl_2)
        pairs(end+1) = struct('name', all_imgs(i).name, 'img_path', fullfile(raw_dir, all_imgs(i).name), 'lbl_path', lbl_2); %#ok<SAGROW>
    end
end

% Filter khusus test split (20%) jika tersedia
split_json = fullfile(dataset_root, 'split_60_20_20.json');
if USE_TEST_SPLIT_ONLY && isfile(split_json)
    split_data = jsondecode(fileread(split_json));
    if isfield(split_data, 'test')
        test_entries = split_data.test;
        if isnumeric(test_entries)
            % Konversi indeks 0-based Python ke 1-based MATLAB
            valid_idx = test_entries(:) + 1;
            valid_idx = valid_idx(valid_idx >= 1 & valid_idx <= numel(pairs));
            pairs = pairs(valid_idx);
        elseif iscell(test_entries) || isstring(test_entries)
            test_stems = erase(string(test_entries), {'.png', '_L'});
            pair_stems = erase(string({pairs.name}), '.png');
            pairs = pairs(ismember(pair_stems, test_stems));
        end
        fprintf('[INFO] Menggunakan subset Test Set dari split_60_20_20.json (%d citra)\n', numel(pairs));
    end
end

total_available = numel(pairs);
if total_available == 0
    error('Tidak ada pasangan citra dan label yang valid.');
end

% Tentukan indeks citra yang akan disimpan sebagai 5 sampel visual
sample_indices = unique(round(linspace(1, total_available, min(NUM_SAMPLES, total_available))));

if PROCESS_ALL
    eval_indices = 1:total_available;
    fprintf('[MODE] Memproses SELURUH %d citra, menyimpan %d sampel gambar...\n\n', total_available, numel(sample_indices));
else
    eval_indices = sample_indices;
    fprintf('[MODE] Memproses %d citra sampel saja...\n\n', numel(eval_indices));
end

%% 3. Loop Evaluasi & Perbandingan Langsung dengan Ground Truth
class_names = {'Sky', 'Building', 'Pole', 'Road', 'Pavement', 'Tree', ...
               'SignSymbol', 'Fence', 'Car', 'Pedestrian', 'Bicyclist'};
num_classes = 11;

conf_unet    = zeros(num_classes, num_classes);
conf_deeplab = zeros(num_classes, num_classes);
times_unet    = [];
times_deeplab = [];

% Struct output berisi 5 sampel hasil perbandingan di workspace
samples = struct('filename', {}, 'image', {}, 'gt_rgb', {}, 'unet_rgb', {}, 'deeplab_rgb', {});

% Warm-up GPU/CPU sekali agar pengukuran waktu tidak bias di iterasi pertama
warm_img = imread(pairs(eval_indices(1)).img_path);
if ~isempty(nets.unetpp),  predict_semantic(warm_img, nets.unetpp);  end
if ~isempty(nets.deeplab), predict_semantic(warm_img, nets.deeplab); end

for idx_pos = 1:numel(eval_indices)
    k = eval_indices(idx_pos);
    img    = imread(pairs(k).img_path);
    gt_raw = imread(pairs(k).lbl_path);
    [gt_idx, gt_rgb] = rgb_to_camvid11(gt_raw);

    % Prediksi U-Net++
    if ~isempty(nets.unetpp)
        tic;
        [unet_rgb, unet_idx] = predict_semantic(img, nets.unetpp);
        t_u = toc;
        times_unet(end+1) = t_u; %#ok<SAGROW>
        conf_unet = conf_unet + update_confusion(gt_idx, unet_idx, num_classes);
    else
        unet_rgb = zeros(size(img), 'uint8'); t_u = NaN;
    end

    % Prediksi DeepLabV3+
    if ~isempty(nets.deeplab)
        tic;
        [deeplab_rgb, deeplab_idx] = predict_semantic(img, nets.deeplab);
        t_d = toc;
        times_deeplab(end+1) = t_d; %#ok<SAGROW>
        conf_deeplab = conf_deeplab + update_confusion(gt_idx, deeplab_idx, num_classes);
    else
        deeplab_rgb = zeros(size(img), 'uint8'); t_d = NaN;
    end

    % Simpan & tampilkan hanya jika termasuk dalam 5 sampel terpilih
    if ismember(k, sample_indices)
        s_num = numel(samples) + 1;
        samples(s_num).filename    = pairs(k).name;
        samples(s_num).image       = img;
        samples(s_num).gt_rgb      = gt_rgb;
        samples(s_num).unet_rgb    = unet_rgb;
        samples(s_num).deeplab_rgb = deeplab_rgb;

        fig = figure('Name', sprintf('Sampel %d - %s', s_num, pairs(k).name), ...
                     'Position', [60, 120, 1500, 380]);
        subplot(1, 4, 1); imshow(img);         title(['Citra Asli (' pairs(k).name ')'], 'Interpreter', 'none');
        subplot(1, 4, 2); imshow(gt_rgb);      title('Ground Truth (11 Kelas)');
        subplot(1, 4, 3); imshow(unet_rgb);    title(sprintf('U-Net++ ResNet34 (%.3f dtk)', t_u));
        subplot(1, 4, 4); imshow(deeplab_rgb); title(sprintf('DeepLabV3+ ResNet34 (%.3f dtk)', t_d));

        saveas(fig, fullfile(samples_dir, sprintf('matlab_sample_%d.png', s_num)));
    end

    if mod(idx_pos, 20) == 0 || idx_pos == numel(eval_indices)
        fprintf('Progress: %d / %d citra selesai diproses...\n', idx_pos, numel(eval_indices));
    end
end

%% 4. Cetak Ringkasan Metrik Evaluasi di MATLAB
fprintf('\n====================================================================\n');
fprintf('   HASIL EVALUASI DI MATLAB (%d CITRA) vs GROUND TRUTH\n', numel(eval_indices));
fprintf('====================================================================\n');
[acc_u, iou_u, miou_u] = compute_metrics_matlab(conf_unet);
[acc_d, iou_d, miou_d] = compute_metrics_matlab(conf_deeplab);

fprintf('%-18s | %-21s | %-21s\n', 'Metrik / Kelas', 'U-Net++ (ResNet34)', 'DeepLabV3+ (ResNet34)');
fprintf('--------------------------------------------------------------------\n');
fprintf('%-18s | %20.2f%% | %20.2f%%\n', 'Pixel Accuracy', acc_u*100, acc_d*100);
fprintf('%-18s | %20.2f%% | %20.2f%%\n', 'Mean IoU (mIoU)', miou_u*100, miou_d*100);
fprintf('%-18s | %17.4f dtk | %17.4f dtk\n', 'Avg Waktu/Citra', mean(times_unet), mean(times_deeplab));
fprintf('--------------------------------------------------------------------\n');
for c = 1:num_classes
    fprintf('%-18s | %20.2f%% | %20.2f%%\n', class_names{c}, iou_u(c)*100, iou_d(c)*100);
end
fprintf('====================================================================\n');
fprintf('[OK] %d gambar perbandingan disimpan di: %s\n', numel(samples), samples_dir);


%% ==================== FUNGSI HELPER LOKAL ====================
function [gt_idx, gt_rgb] = rgb_to_camvid11(label_rgb)
    % Pemetaan 32 warna asli CamVid ke indeks kelas 1..11 (0 = Void)
    lut_table = [
        128 128 128  1; ... % Sky
        128   0   0  2;   0 128  64  2; 192   0 192  2;  64 192   0  2;  64   0  64  2; ... % Building
        192 192 128  3;   0   0  64  3; ... % Pole
        128  64 128  4; 128   0 192  4; 192   0  64  4; 128 128 192  4; ... % Road
          0   0 192  5;  64 192 128  5; ... % Pavement
        128 128   0  6; 192 192   0  6; ... % Tree
        192 128 128  7; 128 128  64  7;   0  64  64  7; ... % SignSymbol
         64  64 128  8; ... % Fence
         64   0 128  9;  64 128 192  9; 192 128 192  9; 192  64 128  9; 128  64  64  9; ... % Car
         64  64   0 10; 192 128  64 10;  64   0 192 10;  64 128  64 10; ... % Pedestrian
          0 128 192 11; 192   0 128 11  ... % Bicyclist
    ];

    lut_keys = uint32(lut_table(:,1))*65536 + uint32(lut_table(:,2))*256 + uint32(lut_table(:,3));
    lut_vals = uint8(lut_table(:,4));

    R = uint32(label_rgb(:,:,1));
    G = uint32(label_rgb(:,:,2));
    B = uint32(label_rgb(:,:,3));
    packed = R*65536 + G*256 + B;

    [tf, loc] = ismember(packed, lut_keys);
    gt_idx = zeros(size(packed), 'uint8');
    gt_idx(tf) = lut_vals(loc(tf));

    cmap = [
        128 128 128; 128 0 0; 192 192 128; 128 64 128; 0 0 192; 128 128 0;
        192 128 128; 64 64 128; 64 0 128; 64 64 0; 0 128 192
    ] / 255.0;
    gt_rgb = label2rgb(gt_idx, cmap, [0 0 0]);
end

function cmat = update_confusion(gt_idx, pred_idx, num_classes)
    valid = (gt_idx >= 1) & (gt_idx <= num_classes) & (pred_idx >= 1) & (pred_idx <= num_classes);
    lin = sub2ind([num_classes, num_classes], double(gt_idx(valid)), double(pred_idx(valid)));
    cmat = reshape(accumarray(lin, 1, [num_classes^2, 1]), [num_classes, num_classes]);
end

function [acc, iou, miou] = compute_metrics_matlab(cmat)
    acc = sum(diag(cmat)) / (sum(cmat(:)) + 1e-8);
    inter = diag(cmat);
    uni = sum(cmat, 2) + sum(cmat, 1)' - inter;
    iou = inter ./ (uni + 1e-8);
    miou = mean(iou, 'omitnan');
end