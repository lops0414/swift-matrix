import std;
import np;

int main() {
    np::Mat<double> a(std::vector<std::size_t>{3,3}, 0.0);
    double v[9] = {4,1,2, 1,3,0.5, 2,0.5,1};
    for(int i=0;i<9;++i) a.dense_data[i]=v[i];
    auto e = np::eigen_selfadjoint_exact(a);
    for(int i=0;i<3;++i) std::printf("lam %d %.17g\n", i, e.values.dense_data[i]);
    for(int r=0;r<3;++r){ for(int c=0;c<3;++c) std::printf("%.17g ", e.vectors.dense_data[r*3+c]); std::printf("\n"); }
    double residual=0;
    for(int r=0;r<3;++r) for(int c=0;c<3;++c){
        double av=0; for(int k=0;k<3;++k) av += a.dense_data[r*3+k]*e.vectors.dense_data[k*3+c];
        double vd=e.vectors.dense_data[r*3+c]*e.values.dense_data[c];
        residual=std::max(residual,std::abs(av-vd));
    }
    std::printf("residual %.17g\n", residual);
    double residualT=0;
    for(int r=0;r<3;++r) for(int c=0;c<3;++c){
        double av=0; for(int k=0;k<3;++k) av += a.dense_data[r*3+k]*e.vectors.dense_data[c*3+k];
        double vd=e.vectors.dense_data[r*3+c]*e.values.dense_data[c];
        residualT=std::max(residualT,std::abs(av-vd));
    }
    std::printf("residualT %.17g\n", residualT);
}
