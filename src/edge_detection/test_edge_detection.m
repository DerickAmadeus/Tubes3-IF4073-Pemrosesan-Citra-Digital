% Skrip Pengujian Mandiri Modul Edge Detection

clc; clear; close all;

% 1. Inisialisasi Jalur Dataset
current_dir = fileparts(mfilename('fullpath'));
root_dir    = fullfile(current_dir, '..', '..');
image_files = dir(fullfile(root_dir, 'datasets', '**', '*.jpg'));

if isempty(image_files)
    error('File gambar tidak ditemukan di folder datasets! Pastikan folder datasets terisi gambar BSDS500.');
end

img_path = fullfile(image_files(1).folder, image_files(1).name);
fprintf('Menguji gambar: %s\n', image_files(1).name);
img = imread(img_path);

% 2. Buat Jendela Utama Tunggal dengan Sistem Tab
main_fig = figure('Name', ['Pengujian Edge Detection & Segmentasi - ', image_files(1).name], ...
                  'NumberTitle', 'off', 'Position', [100, 100, 1200, 750]);

tab_group = uitabgroup(main_fig);

% TAB 1: PERBANDINGAN 6 OPERATOR
tab1 = uitab(tab_group, 'Title', 'Perbandingan 6 Operator');

operators = {'roberts', 'prewitt', 'sobel', 'laplace', 'log', 'canny'};

for i = 1:length(operators)
    op = operators{i};
    
    % Eksekusi Deteksi Tepi & Segmentasi
    [edge_img, msg] = edge_detector(img, op);
    if ~isempty(msg), continue; end
    
    % Konfigurasi Parameter Khusus Per-Operator
    switch op
        case 'roberts'
            op_method = 'percentile'; op_val = 90; op_rad = 4; op_area = 500;
        case {'prewitt', 'sobel'}
            op_method = 'percentile'; op_val = 96; op_rad = 7; op_area = 500;
        case {'laplace', 'log'}
            op_method = 'percentile'; op_val = 94; op_rad = 6; op_area = 500;
        case 'canny'
            op_method = 'auto';       op_val = []; op_rad = 4; op_area = 500;
    end
    
    [segmented_img, ~] = segment_object_edge(img, edge_img, op_method, op_val, op_rad, op_area);
    
    % Plot Tepi pada Tab 1
    ax_edge = subplot(3, 4, (i-1)*2 + 1, 'Parent', tab1);
    imshow(edge_img, 'Parent', ax_edge);
    title(ax_edge, ['Tepi: ', upper(op)]);
    
    % Plot Segmentasi pada Tab 1
    ax_seg = subplot(3, 4, (i-1)*2 + 2, 'Parent', tab1);
    imshow(segmented_img, 'Parent', ax_seg);
    title(ax_seg, ['Segmentasi: ', upper(op)]);
end

% TAB 2: ANALISIS DETAIL ALUR (SOBEL)
tab2 = uitab(tab_group, 'Title', 'Analisis Detail Alur (Sobel)');

[edge_sobel, ~] = edge_detector(img, 'sobel');
[seg_sobel, mask_sobel] = segment_object_edge(img, edge_sobel, 'percentile', 96, 7, 500);

ax1 = subplot(2, 2, 1, 'Parent', tab2);
imshow(img, 'Parent', ax1);
title(ax1, '1. Citra Asli');

ax2 = subplot(2, 2, 2, 'Parent', tab2);
imshow(edge_sobel, 'Parent', ax2);
title(ax2, '2. Edge Map (Sobel)');

ax3 = subplot(2, 2, 3, 'Parent', tab2);
imshow(mask_sobel, 'Parent', ax3);
title(ax3, '3. Binary Mask Padat (Morphology + Fill Holes)');

ax4 = subplot(2, 2, 4, 'Parent', tab2);
imshow(seg_sobel, 'Parent', ax4);
title(ax4, '4. Hasil Segmentasi Objek');

fprintf('\nPengujian selesai! \n');