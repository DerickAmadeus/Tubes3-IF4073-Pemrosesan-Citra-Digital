function [segmented_img, merged_label_map, split_label_map] = split_merge(img, thresh, min_dim)
% Segmentasi citra menggunakan metode Split and Merge (Divide and Conquer)
%
% Penggunaan:
%   [segmented_img, merged_label_map, split_label_map] = split_merge(img, thresh)
%   [segmented_img, merged_label_map, split_label_map] = split_merge(img, thresh, min_dim)
%
% Input:
%   - img              : Citra masukan (RGB atau Grayscale)
%   - thresh           : Threshold standar deviasi untuk homogenitas (default: 15)
%   - min_dim          : Dimensi terkecil blok quadtree (default: 4)
%
% Output:
%   - segmented_img    : Citra hasil segmentasi (uint8 / double)
%   - merged_label_map : Matriks label region akhir setelah tahap merge
%   - split_label_map  : Matriks label region awal hasil tahap split quadtree

    % Inisialisasi Parameter Default
    if nargin < 2 || isempty(thresh)
        thresh = 15;
    end
    if nargin < 3 || isempty(min_dim)
        min_dim = 4;
    end

    is_uint8 = isinteger(img);
    img_dbl = double(img);

    % Quadtree Splitting
    [blocks, split_label_map] = split_quadtree(img, thresh, min_dim);

    % Region Merging
    [merged_label_map, num_regions] = merge_regions(img, split_label_map, blocks, thresh);

    % Rekonstruksi Citra Hasil Segmentasi
    % Mewarnai setiap region dengan nilai rata-rata piksel asli di wilayah tersebut
    segmented_img = zeros(size(img_dbl));

    if size(img, 3) == 3
        % Citra RGB
        for c = 1:3
            ch_in = img_dbl(:,:,c);
            ch_out = zeros(size(ch_in));
            for k = 1:num_regions
                mask = (merged_label_map == k);
                ch_out(mask) = mean(ch_in(mask));
            end
            segmented_img(:,:,c) = ch_out;
        end
    else
        % Citra Grayscale
        for k = 1:num_regions
            mask = (merged_label_map == k);
            segmented_img(mask) = mean(img_dbl(mask));
        end
    end

    % Kembalikan tipe data ke uint8 jika citra masukan awal uint8
    if is_uint8
        segmented_img = uint8(segmented_img);
    end
end
