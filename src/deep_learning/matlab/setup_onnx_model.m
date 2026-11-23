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
            try
                % MATLAB R2023b atau lebih baru
                nets.(key) = importNetworkFromONNX(fpath);
            catch
                % Fallback untuk MATLAB R2020b - R2023a agar tetap menghasilkan dlnetwork
                nets.(key) = importONNXNetwork(fpath, 'TargetNetwork', 'dlnetwork');
            end
            fprintf('[OK] Berhasil memuat model %s\n', key);
        else
            warning('File model tidak ditemukan: %s', fpath);
        end
    end
end
