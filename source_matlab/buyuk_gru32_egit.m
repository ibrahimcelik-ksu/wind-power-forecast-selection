function [val,testTah] = buyuk_gru32_egit(X,Y,temel,egitim,dog,test)
% BUYUK_GRU32_EGIT  Makaledeki dis-saha saglamlik GRU'sunun egitim cekirdegi.
% 32 gizli birim, MAE, 20 epoch, Adam lr=0.002, batch=192, seeds 17/41/73.
% X: N x 48, [power1 wind1 ... power24 wind24] standartlastirilmis.
% Y: N x 6 normalize guc artisi.
% temel: N x 1 per-unit son guc.
% egitim/dog/test: onceden belirlenmis indeksler.
%
% NOT: Makaledeki dis-saha protokolunde egitim indeksleri turbin tabakali ve
% saha-yili basina en fazla 12,288; dogrulama en fazla 1,536 gecmistir.
% Bu yordam bu indeksleri kendi secmez; secilmis indeksleri birebir kullanir.

X=single(X); Y=single(Y);
val=zeros(numel(dog),6); testTah=zeros(numel(test),6);
h=32;
for seed=[17,41,73]
    rng(seed,'twister');
    par.w=weight(4+h,2*h); par.b=dlarray(zeros(2*h,1,'single'));
    par.wc=weight(4+h,h); par.bc=dlarray(zeros(h,1,'single'));
    par.wo=dlarray(0.02*randn(6,h,'single')); par.bo=dlarray(zeros(6,1,'single'));
    m=[]; vv=[]; iter=0; best=Inf;
    rng(43,'twister');
    for epoch=1:20
        order=egitim(randperm(numel(egitim)));
        for j=1:192:numel(order)
            id=order(j:min(j+191,end)); iter=iter+1;
            grad=dlfeval(@gradfun,par,X(id,:),Y(id,:));
            [par,m,vv]=adamupdate(par,grad,m,vv,iter,0.002,0.9,0.999);
        end
        e=predictInc(par,X(dog,:))-Y(dog,:);
        score=mean(abs(e),'all');
        if score<best, best=score; chosen=par; end
    end
    val=val+clip(temel(dog)+double(predictInc(chosen,X(dog,:))))/3;
    testTah=testTah+clip(temel(test)+double(predictInc(chosen,X(test,:))))/3;
end
end

function w=weight(in,out)
w=dlarray(randn(out,in,'single')/sqrt(in));
end
function g=gradfun(p,x,y)
e=forward(p,x)-y'; L=mean(abs(e),'all'); g=dlgradient(L,p);
end
function y=predictInc(p,x)
y=zeros(size(x,1),6,'single');
for j=1:512:size(x,1)
    id=j:min(j+511,size(x,1)); y(id,:)=extractdata(forward(p,x(id,:)))';
end
end
function y=forward(p,x)
n=size(x,1); s=dlarray(zeros(32,n,'single')); bos=zeros(2,n,'single');
for j=1:24
    a=[x(:,2*j-1:2*j)';bos]; joined=[a;s];
    g=p.w*joined+p.b; z=sigmoid(g(1:32,:)); r=sigmoid(g(33:end,:));
    cand=tanh(p.wc*[a;r.*s]+p.bc); s=z.*s+(1-z).*cand;
end
y=p.wo*s+p.bo;
end
function y=clip(x)
y=max(0,min(1.05,x));
end
