function [blocks, label_map] = split_quadtree(img, thresh, min_dim)
% Membagi citra secara rekursif menjadi struktur Quadtree (Split)
%
% Penggunaan:
%   [blocks, label_map] = split_quadtree(img, thresh, min_dim)
%
% Input:
%   - img       : Citra masukan (Grayscale / RGB)
%   - thresh    : Threshold standar deviasi untuk pengujian homogenitas
%   - min_dim   : Ukuran dimensi blok terkecil yang diizinkan (default: 4)
%
% Output:
%   - blocks    : Struct array berisi daftar region hasil split (x, y, w, h, id, mean_val)
%   - label_map : Matriks label berukuran sama dengan citra (ID region tiap piksel)

    % Inisialisasi Parameter Default
    if nargin < 3 || isempty(min_dim)
        min_dim = 4;
    end

    % Konversi citra ke Grayscale double
    if size(img, 3) == 3
        gray_img = double(rgb2gray(img));
    else
        gray_img = double(img);
    end

    [h, w] = size(gray_img);
    label_map = zeros(h, w);
    blocks = [];

    % Pembagian Rekursif Quadtree
    [blocks, label_map] = do_split(gray_img, 1, 1, w, h, thresh, min_dim, blocks, label_map);
end

function [blocks, label_map] = do_split(gray_img, x, y, w, h, thresh, min_dim, blocks, label_map)
    region = gray_img(y:y+h-1, x:x+w-1);
    std_val = std(region(:));

    % Predikat Homogenitas Q(R):
    % Jika standar deviasi <= thresh ATAU ukuran blok sudah mencapai min_dim maka split dihentikan (blok dianggap homogen)
    if std_val <= thresh || w <= min_dim || h <= min_dim
        block_id = length(blocks) + 1;

        node.id = block_id;
        node.x = x;
        node.y = y;
        node.w = w;
        node.h = h;
        node.mean_val = mean(region(:));
        node.std_val = std_val;

        if isempty(blocks)
            blocks = node;
        else
            blocks(block_id) = node;
        end

        label_map(y:y+h-1, x:x+w-1) = block_id;
    else
        % Jika TIDAK homogen maka split menjadi 4 kuadran
        w1 = floor(w / 2);
        w2 = w - w1;
        h1 = floor(h / 2);
        h2 = h - h1;

        % Kuadran Kiri Atas 
        [blocks, label_map] = do_split(gray_img, x, y, w1, h1, thresh, min_dim, blocks, label_map);
        % Kuadran Kanan Atas
        [blocks, label_map] = do_split(gray_img, x + w1, y, w2, h1, thresh, min_dim, blocks, label_map);
        % Kuadran Kiri Bawah
        [blocks, label_map] = do_split(gray_img, x, y + h1, w1, h2, thresh, min_dim, blocks, label_map);
        % Kuadran Kanan Bawah
        [blocks, label_map] = do_split(gray_img, x + w1, y + h1, w2, h2, thresh, min_dim, blocks, label_map);
    end
end
