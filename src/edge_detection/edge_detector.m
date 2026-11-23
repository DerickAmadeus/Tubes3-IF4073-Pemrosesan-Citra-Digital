function [Jedge, msg] = edge_detector(img, method, varargin)
% Fungsi utama deteksi tepi untuk berbagai operator
% 
% Penggunaan:
%   [Jedge, msg] = edge_detector(img, method, varargin)
%
% Input:
%   - img      : Citra masukan (RGB atau Grayscale)
%   - method   : Nama operator ('sobel', 'prewitt', 'roberts', 'laplace', 'log', 'canny')
%   - varargin : Parameter opsional sesuai operator
%
% Output:
%   - Jedge    : Citra hasil deteksi tepi (uint8)
%   - msg      : Pesan error (string)

    msg = '';
    Jedge = [];
    
    % Validasi dan Konversi Citra ke Grayscale jika masukan RGB
    if size(img, 3) == 3
        I = double(rgb2gray(img));
    else
        I = double(img);
    end

    % Pemilihan Operator Deteksi Tepi
    switch lower(method)
        case 'sobel'
            Jedge = apply_sobel(I);

        case 'prewitt'
            Jedge = apply_prewitt(I);

        case 'roberts'
            Jedge = apply_roberts(I);

        case 'laplace'
            % Parsing parameter: variant (preset/custom), custom_H (matriks 3x3)
            variant = '8-neighbor-neg';
            custom_H = [];
            if ~isempty(varargin), variant = varargin{1}; end
            if length(varargin) >= 2, custom_H = varargin{2}; end
            [Jedge, msg] = apply_laplace(I, variant, custom_H);

        case 'log'
            % Parsing parameter: sigma, laplace_variant, custom_H
            sigma = 1.4;
            variant = '8-neighbor-neg';
            custom_H = [];
            if ~isempty(varargin), sigma = varargin{1}; end
            if length(varargin) >= 2, variant = varargin{2}; end
            if length(varargin) >= 3, custom_H = varargin{3}; end
            [Jedge, msg] = apply_log(I, sigma, variant, custom_H);

        case 'canny'
            % Parsing parameter: is_auto, thresh [t_low, t_high], sigma
            is_auto = true;
            thresh = [];
            sigma = 1.4;
            if ~isempty(varargin), is_auto = varargin{1}; end
            if length(varargin) >= 2 && ~is_auto, thresh = varargin{2}; end
            if length(varargin) >= 3, sigma = varargin{3}; end
            Jedge = apply_canny(I, is_auto, thresh, sigma);

        otherwise
            msg = 'Operator tidak dikenali! Pilih: sobel, prewitt, roberts, laplace, log, atau canny.';
            error(msg);
    end
end

% ==================================
% IMPLEMENTASI OPERATOR DETEKSI TEPI
% ==================================

function Jedge = apply_sobel(I)
    % Matriks Mask Sobel
    Sx = [-1 0 1; -2 0 2; -1 0 1];
    Sy = [1 2 1; 0 0 0; -1 -2 -1];
    
    % Konvolusi 2D arah x dan y
    Jx = conv2(I, double(Sx), 'same');
    Jy = conv2(I, double(Sy), 'same');
    
    % Perhitungan Kekuatan Tepi (Euclidean Distance)
    Jedge_double = sqrt(Jx.^2 + Jy.^2);
    Jedge = uint8(Jedge_double);
end

function Jedge = apply_prewitt(I)
    % Matriks Mask Prewitt
    Px = [-1 0 1; -1 0 1; -1 0 1];
    Py = [-1 -1 -1; 0 0 0; 1 1 1];
    
    % Konvolusi 2D arah x dan y
    Jx = conv2(I, double(Px), 'same');
    Jy = conv2(I, double(Py), 'same');
    
    % Perhitungan Kekuatan Tepi (Euclidean Distance)
    Jedge_double = sqrt(Jx.^2 + Jy.^2);
    Jedge = uint8(Jedge_double);
end

function Jedge = apply_roberts(I)
    % Matriks Mask Roberts
    Rx = [1 0; 0 -1];
    Ry = [0 1; -1 0];
    
    % Konvolusi 2D arah x dan y
    Jx = conv2(I, double(Rx), 'same');
    Jy = conv2(I, double(Ry), 'same');
    
    % Perhitungan Kekuatan Tepi (Euclidean Distance)
    Jedge_double = sqrt(Jx.^2 + Jy.^2);
    Jedge = uint8(Jedge_double);
end

function [Jedge, msg] = apply_laplace(I, variant, custom_H)
    msg = '';
    Jedge = [];

    % Pemilihan Kernel Laplace H berdasarkan Preset / Custom
    switch lower(variant)
        % 8-Tetangga, Pusat -8 (Default)
        case '8-neighbor-neg' 
            H = [1 1 1; 1 -8 1; 1 1 1];

        % 4-Tetangga, Pusat -4
        case '4-neighbor-neg' 
            H = [0 1 0; 1 -4 1; 0 1 0];

        % 8-Tetangga, Pusat +8
        case '8-neighbor-pos' 
            H = [-1 -1 -1; -1 8 -1; -1 -1 -1];

        % 4-Tetangga, Pusat +4
        case '4-neighbor-pos' 
            H = [0 -1 0; -1 4 -1; 0 -1 0];

        % Mode Input Custom Matriks
        case 'custom'         
            if isempty(custom_H)
                msg = 'Matriks kernel belum dimasukkan!';
                return;
            end
            
            % Validasi ukuran kernel 3x3
            if ~isequal(size(custom_H), [3 3])
                msg = 'Ukuran kernel harus 3x3!';
                return;
            end
            
            % Validasi total seluruh elemen == 0
            if abs(sum(custom_H(:))) > 1e-4
                msg = sprintf('Kernel Laplace tidak valid! Total seluruh elemen harus 0 (saat ini: %.2f)', sum(custom_H(:)));
                return;
            end
            
            H = custom_H;

        otherwise
            % Fallback default
            H = [1 1 1; 1 -8 1; 1 1 1]; 
    end

    % Konvolusi dengan Kernel H 
    J_double = abs(conv2(I, double(H), 'same'));
    Jedge = uint8(J_double);
end

function [Jedge, msg] = apply_log(I, sigma, variant, custom_H)
    % Operasi 2 Tahap: Gaussian Smoothing + Laplace

    % 1. Image Smoothing dengan Gaussian Filter
    I_smooth = imgaussfilt(I, sigma);
    
    % 2. Terapkan Operator Laplace pada citra hasil smoothing
    [Jedge, msg] = apply_laplace(I_smooth, variant, custom_H);
end

function Jedge = apply_canny(I, is_auto, thresh, sigma)
    I_gray = uint8(I);

    if is_auto
        % Mode Otomatis
        BW = edge(I_gray, 'Canny');
    else
        % Mode Custom Parameter Threshold dan Sigma
        if isempty(thresh)
            BW = edge(I_gray, 'Canny', [], sigma);
        else
            BW = edge(I_gray, 'Canny', thresh, sigma);
        end
    end

    % Konversi biner ke uint8 agar skala intensitas visualnya serasi
    Jedge = uint8(BW) * 255;
end