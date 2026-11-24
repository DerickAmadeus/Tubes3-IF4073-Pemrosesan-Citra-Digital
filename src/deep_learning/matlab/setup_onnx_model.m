function nets = setup_onnx_model(models_dir, keys)
    % SETUP_ONNX_MODEL Memuat model ONNX U-Net++ dan DeepLabV3+ sebagai dlnetwork.
    %
    %   nets = setup_onnx_model()                     -> muat kedua model
    %   nets = setup_onnx_model(models_dir)           -> muat kedua model dari folder lain
    %   nets = setup_onnx_model([], {'deeplab'})      -> muat model tertentu saja
    %
    % Key model yang tersedia: 'unetpp', 'deeplab'.
    base_dir = fileparts(mfilename('fullpath'));
    if nargin < 1 || isempty(models_dir)
        models_dir = fullfile(base_dir, '..', '..', 'models');
    elseif ~java.io.File(models_dir).isAbsolute()
        models_dir = fullfile(pwd, models_dir);
    end

    nets = struct('unetpp', [], 'deeplab', []);
    files = struct( ...
        'unetpp',  fullfile(models_dir, 'camvid_unetpp_resnet34.onnx'), ...
        'deeplab', fullfile(models_dir, 'camvid_deeplab_resnet34.onnx') ...
    );

    if nargin < 2 || isempty(keys)
        keys = fieldnames(files);
    else
        keys = cellstr(keys);
    end

    % importNetworkFromONNX menulis package layer kustom (+nama_model) ke folder kerja aktif.
    % Pindah sementara ke folder ini agar package selalu berada di src/deep_learning/matlab.
    old_dir = cd(base_dir);
    restore_dir = onCleanup(@() cd(old_dir));

    for i = 1:numel(keys)
        key = keys{i};
        fpath = files.(key);
        if isfile(fpath)
            % Peringatan "operator tidak didukung" dari importer diredam karena placeholder-nya
            % langsung diganti oleh apply_onnx_patches. Jika ada operator lain yang belum
            % ditangani, initialize di apply_onnx_patches tetap akan gagal dengan error.
            warn_state = warning('off', 'all');
            try
                % MATLAB R2023b atau lebih baru
                net = importNetworkFromONNX(fpath);
            catch
                % Fallback untuk MATLAB R2020b - R2023a agar tetap menghasilkan dlnetwork
                net = importONNXNetwork(fpath, 'TargetNetwork', 'dlnetwork');
            end
            warning(warn_state);
            [~, pkg_name] = fileparts(fpath);
            nets.(key) = apply_onnx_patches(net, fullfile(base_dir, ['+' pkg_name]), ...
                                            fullfile(base_dir, 'onnx_patches'));
            fprintf('[OK] Berhasil memuat model %s\n', key);
        else
            warning('File model tidak ditemukan: %s', fpath);
        end
    end
end

function net = apply_onnx_patches(net, pkg_dir, patch_dir)
% Operator ONNX yang tidak didukung importer diganti placeholder kosong di
% +<model>/+ops/. Placeholder tersebut ditimpa dengan implementasi di folder
% onnx_patches/ (mis. Resize bilinear align_corners pada DeepLabV3+), lalu
% jaringan diinisialisasi agar siap dipakai predict.
    patched = false;
    patches = dir(fullfile(patch_dir, '*.m'));
    for k = 1:numel(patches)
        target = fullfile(pkg_dir, '+ops', patches(k).name);
        if isfile(target) && contains(fileread(target), 'Placeholder function')
            copyfile(fullfile(patch_dir, patches(k).name), target, 'f');
            patched = true;
        end
    end
    if patched
        rehash;
    end
    if ~net.Initialized
        in_size = net.Layers(1).InputSize;
        net = initialize(net, dlarray(zeros([in_size 1], 'single'), 'SSCB'));
    end
end
