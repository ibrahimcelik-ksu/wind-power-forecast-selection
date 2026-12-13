% Python gerektirmeyen modeller: Ridge, LAD, GRU, BiLSTM, Transformer.
paket_hazirla();
dosya = veri_dosyasi_bul("");
veri_dogrula(dosya);
transformer_kontrol;
transformer_egitim_kontrol;
modeller = ["Ridge","LAD","GRU-MSE","GRU-MAE","BiLSTM-MSE", ...
            "Transformer-MSE","Transformer-MAE"];
T = kaynak_deneyi(dosya,modeller);
writetable(T,fullfile(fileparts(mfilename('fullpath')),'kaynak_sonuclari_MATLAB.csv'));
fprintf('\nMATLAB modelleri tamamlandi. LightGBM bu adimda bilerek atlandi.\n');
disp(T(T.Ufuk_dk==60 & T.Kural=="Sürekli",:));
