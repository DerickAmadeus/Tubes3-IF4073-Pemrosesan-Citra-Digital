function [gt_idx, gt_rgb] = rgb_to_camvid11(label_rgb)
% Pemetaan 32 warna asli label CamVid ke indeks kelas 1..11 (0 = Void)
%
% Input:
%   - label_rgb : Citra label CamVid berwarna (H x W x 3, uint8)
%
% Output:
%   - gt_idx    : Matriks indeks kelas (uint8), 1..11 = kelas, 0 = Void
%   - gt_rgb    : Visualisasi label 11 kelas (Void ditampilkan hitam)

    % Tabel pengelompokan [R G B kelas] (identik dengan CAMVID_32_TO_11 di dataset.py)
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

    % Kemas RGB menjadi satu bilangan 24-bit agar pencocokan warna cukup satu kali ismember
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
