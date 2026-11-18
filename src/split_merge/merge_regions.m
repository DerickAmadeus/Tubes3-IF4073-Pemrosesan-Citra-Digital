function [merged_label_map, num_regions] = merge_regions(img, label_map, blocks, thresh)
% Fungsi untuk menggabungkan region-region bertetangga yang homogen (Merge)
%
% Penggunaan:
%   [merged_label_map, num_regions] = merge_regions(img, label_map, blocks, thresh)
%
% Input:
%   - img              : Citra masukan (Grayscale / RGB)
%   - label_map        : Matriks label region hasil split_quadtree
%   - blocks           : Struct array berisi metadata region hasil split_quadtree
%   - thresh           : Threshold standar deviasi untuk penggabungan region
%
% Output:
%   - merged_label_map : Matriks label piksel setelah region homogen digabungkan
%   - num_regions      : Total jumlah region akhir yang terbentuk setelah merging

    % Inisialisasi Parameter & Data Region
    if size(img, 3) == 3
        gray_img = double(rgb2gray(img));
    else
        gray_img = double(img);
    end

    num_blocks = length(blocks);
    parent = 1:num_blocks; 

    % Hitung statistik dasar (N, Sum, SumSq) untuk tiap blok awal
    N = zeros(1, num_blocks);
    sum_x = zeros(1, num_blocks);
    sum_sq = zeros(1, num_blocks);

    for k = 1:num_blocks
        b = blocks(k);
        sub_img = gray_img(b.y : b.y + b.h - 1, b.x : b.x + b.w - 1);
        pixels = sub_img(:);
        N(k) = length(pixels);
        sum_x(k) = sum(pixels);
        sum_sq(k) = sum(pixels.^2);
    end

    % Identifikasi Pasangan Region Bertetangga
    adj_pairs = [];
    
    % Tetangga Horizontal
    h_diff = label_map(:, 1:end-1) ~= label_map(:, 2:end);
    [row_h, col_h] = find(h_diff);
    for k = 1:length(row_h)
        u = label_map(row_h(k), col_h(k));
        v = label_map(row_h(k), col_h(k)+1);
        if u ~= v
            adj_pairs = [adj_pairs; min(u,v), max(u,v)]; %#ok<AGROW>
        end
    end
    
    % Tetangga Vertikal
    v_diff = label_map(1:end-1, :) ~= label_map(2:end, :);
    [row_v, col_v] = find(v_diff);
    for k = 1:length(row_v)
        u = label_map(row_v(k), col_v(k));
        v = label_map(row_v(k)+1, col_v(k));
        if u ~= v
            adj_pairs = [adj_pairs; min(u,v), max(u,v)]; %#ok<AGROW>
        end
    end
    
    if ~isempty(adj_pairs)
        adj_pairs = unique(adj_pairs, 'rows');
    end

    % Merging Region
    changed = true;
    while changed
        changed = false;
        
        for k = 1:size(adj_pairs, 1)
            u = adj_pairs(k, 1);
            v = adj_pairs(k, 2);

            root_u = find_set(parent, u);
            root_v = find_set(parent, v);

            if root_u ~= root_v
                n_combo = N(root_u) + N(root_v);
                sum_combo = sum_x(root_u) + sum_x(root_v);
                sum_sq_combo = sum_sq(root_u) + sum_sq(root_v);
                mean_combo = sum_combo / n_combo;
                var_combo = (sum_sq_combo / n_combo) - (mean_combo^2);
                std_combo = sqrt(max(0, var_combo));
                if std_combo <= thresh
                    parent(root_v) = root_u;
                    N(root_u) = n_combo;
                    sum_x(root_u) = sum_combo;
                    sum_sq(root_u) = sum_sq_combo;
                    changed = true;
                end
            end
        end
    end

    % Pemetaan Ulang Label Matriks dan Normalisasi ID Region
    [h, w] = size(label_map);
    merged_label_map = zeros(h, w);
    all_roots = zeros(1, num_blocks);
    for k = 1:num_blocks
        all_roots(k) = find_set(parent, k);
    end

    unique_roots = unique(all_roots);
    num_regions = length(unique_roots);
    root_to_id = zeros(1, max(unique_roots));

    for i = 1:num_regions
        root_to_id(unique_roots(i)) = i;
    end

    for k = 1:num_blocks
        r = find_set(parent, k);
        new_id = root_to_id(r);
        b = blocks(k);
        merged_label_map(b.y : b.y + b.h - 1, b.x : b.x + b.w - 1) = new_id;
    end
end

% Helper Function Find Root dengan Path Compression
function root = find_set(parent, i)
    path = [];
    while parent(i) ~= i
        path = [path, i]; %#ok<AGROW>
        i = parent(i);
    end
    root = i;
    for k = path
        parent(k) = root;
    end
end