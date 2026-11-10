function [segmented_img, binary_mask] = segment_object_edge(img, edge_img, thresh_method, varargin)
% Fungsi utama untuk segmentasi objek utama dari background berdasarkan edge map
%
% Penggunaan:
%   [segmented_img, binary_mask] = segment_object_edge(img, edge_img)
%   [segmented_img, binary_mask] = segment_object_edge(img, edge_img, thresh_method, varargin)
%
% Input:
%   - img           : Citra masukan (RGB atau Grayscale)
%   - edge_img      : Citra hasil deteksi tepi (uint8 / logical)
%   - thresh_method : Metode binarisasi ('otsu', 'percentile', 'manual', atau 'auto')
%   - varargin      : Parameter opsional:
%                     * varargin{1} : Nilai threshold (persentil 0-100 atau manual 0-255)
%                     * varargin{2} : Radius structuring element disk morfologi (default: 3)
%                     * varargin{3} : Ukuran minimal area piksel objek (default: 500)
%
% Output:
%   - segmented_img : Citra hasil segmentasi objek (uint8)
%   - binary_mask   : Mask biner objek padat (logical)

    % 1. Inisialisasi Parameter Default
    if nargin < 3 || isempty(thresh_method)
        thresh_method = 'otsu';
    end

    thresh_val = [];
    se_radius = 3;
    min_area = 500;

    if length(varargin) >= 1, thresh_val = varargin{1}; end
    if length(varargin) >= 2 && ~isempty(varargin{2}), se_radius = varargin{2}; end
    if length(varargin) >= 3 && ~isempty(varargin{3}), min_area = varargin{3}; end

    % 2. Thresholding (Mengubah Edge Map Gradien ke Citra Biner BW)
    if islogical(edge_img)
        BW = edge_img;
    else
        norm_edge = double(edge_img) / 255.0;
        
        switch lower(thresh_method)
            case 'otsu'
                T = graythresh(norm_edge);
                BW = imbinarize(norm_edge, T);

            case 'percentile'
                p = 90;
                if ~isempty(thresh_val), p = thresh_val; end
                T = prctile(norm_edge(:), p);
                BW = norm_edge >= T;

            case 'manual'
                val = 50;
                if ~isempty(thresh_val), val = thresh_val; end
                BW = edge_img >= val;

            case 'auto'
                T = graythresh(norm_edge);
                BW = imbinarize(norm_edge, T);

            otherwise
                T = graythresh(norm_edge);
                BW = imbinarize(norm_edge, T);
        end
    end

    % 3. Operasi Morfologi (Closing Celah Tepi)
    se = strel('disk', se_radius);
    BW_closed = imclose(BW, se);

    % 4. Hole Filling dan Pembersihan Noise Region
    BW_filled = imfill(BW_closed, 'holes');
    binary_mask = bwareaopen(BW_filled, min_area);

    % 5. Masking (Memotong Objek dari Citra Asli)
    segmented_img = img;
    if size(img, 3) == 3
        for c = 1:3
            channel = segmented_img(:,:,c);
            channel(~binary_mask) = 0;
            segmented_img(:,:,c) = channel;
        end
    else
        segmented_img(~binary_mask) = 0;
    end
end