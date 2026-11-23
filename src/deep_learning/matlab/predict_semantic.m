function [seg_rgb, class_indices] = predict_semantic(img, onnx_net)
    [orig_h, orig_w, ~] = size(img);

    % Pastikan citra 3 kanal RGB
    if size(img, 3) == 1
        img = repmat(img, [1, 1, 3]);
    end

    % 1. Deteksi otomatis ukuran input model ONNX ([368 480] atau [384 480])
    input_size = onnx_net.Layers(1).InputSize(1:2);
    img_resized = im2single(imresize(img, input_size, 'bilinear'));

    % 2. Normalisasi ImageNet (identik dengan dataset.py)
    mean_rgb = reshape([0.485, 0.456, 0.406], [1, 1, 3]);
    std_rgb  = reshape([0.229, 0.224, 0.225], [1, 1, 3]);
    img_norm = (img_resized - mean_rgb) ./ std_rgb;

    % 3. Inferensi menggunakan dlnetwork ("SSCB" = Height x Width x Channel x Batch)
    dl_in  = dlarray(img_norm, 'SSCB');
    dl_out = predict(onnx_net, dl_in);
    scores = extractdata(dl_out);

    % 4. Ambil kelas dengan skor tertinggi (1-11) dan kembalikan ke resolusi asli
    [~, class_small] = max(scores, [], 3);
    class_indices = imresize(uint8(class_small), [orig_h, orig_w], 'nearest');

    % 5. Colormap 11 kelas CamVid
    cmap = [
        128 128 128; % 1. Sky
        128   0   0; % 2. Building
        192 192 128; % 3. Pole
        128  64 128; % 4. Road
          0   0 192; % 5. Pavement
        128 128   0; % 6. Tree
        192 128 128; % 7. SignSymbol
         64  64 128; % 8. Fence
         64   0 128; % 9. Car
         64  64   0; % 10. Pedestrian
          0 128 192  % 11. Bicyclist
    ] / 255.0;

    seg_rgb = label2rgb(class_indices, cmap);
end