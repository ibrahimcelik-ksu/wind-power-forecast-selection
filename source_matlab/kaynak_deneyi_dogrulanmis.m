function sonuc = kaynak_deneyi_dogrulanmis(dosya,modeller)
% Once veri_dogrula ile makale veri/pencere protokolunu dogrular,
% sonra kaynak_deneyi.m ile secilen modelleri egitir.
arguments
    dosya (1,1) string = ""
    modeller (1,:) string = ["Ridge","LAD","GRU-MAE","GRU-MSE", ...
        "BiLSTM-MSE","LightGBM-MAE","LightGBM-MSE", ...
        "Transformer-MAE","Transformer-MSE"]
end
paket_hazirla();
dosya = veri_dosyasi_bul(dosya);
veri_dogrula(dosya);
sonuc = kaynak_deneyi(dosya,modeller);
writetable(sonuc,fullfile(fileparts(mfilename('fullpath')),'kaynak_sonuclari_dogrulanmis.csv'));
end
