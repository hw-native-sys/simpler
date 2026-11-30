; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

declare void @llvm.hivm.mem.bar.vst.vld()

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_proj_o_b_hc_post_3_aiv_5(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 1280
  %4 = getelementptr float, ptr addrspace(6) %0, i64 3840
  %5 = getelementptr float, ptr addrspace(6) %0, i64 29440
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %283, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %284

9:                                                ; preds = %6
  %10 = srem i64 %1, 8
  %11 = icmp slt i64 %10, 0
  %12 = add i64 %10, 8
  %13 = select i1 %11, i64 %12, i64 %10
  %14 = sdiv i64 %1, 8
  %15 = mul i64 %14, 8
  %16 = icmp ne i64 %1, %15
  %17 = icmp slt i64 %1, 0
  %18 = icmp ne i1 %17, false
  %19 = and i1 %16, %18
  %20 = add i64 %14, -1
  %21 = select i1 %19, i64 %20, i64 %14
  %22 = mul i64 %21, 8
  %23 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %24 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %25 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %26 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 32)
  %27 = extractvalue { <256 x i1>, i32 } %26, 0
  %28 = extractvalue { <256 x i1>, i32 } %26, 1
  br label %29

29:                                               ; preds = %32, %9
  %30 = phi i64 [ %281, %32 ], [ 0, %9 ]
  %31 = icmp slt i64 %30, %13
  br i1 %31, label %32, label %282

32:                                               ; preds = %29
  %33 = add i64 %22, %30
  %34 = mul i64 %33, 160
  %35 = add i64 %34, 64
  %36 = add i64 %34, 128
  %37 = mul i64 %33, 8
  %38 = mul i64 %33, 16
  %39 = mul i64 %34, 2
  %40 = getelementptr i8, ptr addrspace(6) %3, i64 %39
  %41 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %40, i32 0, i32 14, i32 0)
  %42 = mul i64 %35, 2
  %43 = getelementptr i8, ptr addrspace(6) %3, i64 %42
  %44 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %43, i32 0, i32 14, i32 0)
  %45 = mul i64 %36, 2
  %46 = getelementptr i8, ptr addrspace(6) %3, i64 %45
  %47 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %46, i32 0, i32 14, i32 0)
  %48 = mul i64 %37, 4
  %49 = getelementptr i8, ptr addrspace(6) %5, i64 %48
  %50 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %49, i32 0, i32 3, i32 0)
  %51 = mul i64 %33, 640
  %52 = add i64 %51, 64
  %53 = add i64 %51, 128
  %54 = add i64 %38, 4
  %55 = mul i64 %38, 4
  %56 = getelementptr i8, ptr addrspace(6) %0, i64 %55
  %57 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %56, i32 0, i32 3, i32 0)
  %58 = add i64 %51, 160
  %59 = add i64 %51, 224
  %60 = add i64 %51, 288
  %61 = add i64 %38, 8
  %62 = mul i64 %51, 4
  %63 = getelementptr i8, ptr addrspace(6) %4, i64 %62
  %64 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %63, i32 0, i32 0, i32 0)
  %65 = mul i64 %52, 4
  %66 = getelementptr i8, ptr addrspace(6) %4, i64 %65
  %67 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %66, i32 0, i32 0, i32 0)
  %68 = mul i64 %53, 4
  %69 = getelementptr i8, ptr addrspace(6) %4, i64 %68
  %70 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %69, i32 0, i32 0, i32 0)
  %71 = mul i64 %54, 4
  %72 = getelementptr i8, ptr addrspace(6) %0, i64 %71
  %73 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %72, i32 0, i32 3, i32 0)
  %74 = add i64 %51, 320
  %75 = add i64 %51, 384
  %76 = add i64 %51, 448
  %77 = add i64 %38, 12
  %78 = mul i64 %58, 4
  %79 = getelementptr i8, ptr addrspace(6) %4, i64 %78
  %80 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %79, i32 0, i32 0, i32 0)
  %81 = mul i64 %59, 4
  %82 = getelementptr i8, ptr addrspace(6) %4, i64 %81
  %83 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %82, i32 0, i32 0, i32 0)
  %84 = mul i64 %60, 4
  %85 = getelementptr i8, ptr addrspace(6) %4, i64 %84
  %86 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %85, i32 0, i32 0, i32 0)
  %87 = mul i64 %61, 4
  %88 = getelementptr i8, ptr addrspace(6) %0, i64 %87
  %89 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %88, i32 0, i32 3, i32 0)
  %90 = add i64 %51, 480
  %91 = add i64 %51, 544
  %92 = add i64 %51, 608
  %93 = mul i64 %74, 4
  %94 = getelementptr i8, ptr addrspace(6) %4, i64 %93
  %95 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %94, i32 0, i32 0, i32 0)
  %96 = mul i64 %75, 4
  %97 = getelementptr i8, ptr addrspace(6) %4, i64 %96
  %98 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %97, i32 0, i32 0, i32 0)
  %99 = mul i64 %76, 4
  %100 = getelementptr i8, ptr addrspace(6) %4, i64 %99
  %101 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %100, i32 0, i32 0, i32 0)
  %102 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %41, <256 x i1> %25, i32 0)
  %103 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %44, <256 x i1> %25, i32 0)
  %104 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %47, <256 x i1> %25, i32 0)
  %105 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %57, <256 x i1> %23, i32 1)
  %106 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %50, <256 x i1> %23, i32 1)
  %107 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %73, <256 x i1> %23, i32 1)
  %108 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %89, <256 x i1> %23, i32 1)
  %109 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %102, <64 x float> %106, <256 x i1> %23)
  %110 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %109, <64 x float> %64, <64 x float> %105, <256 x i1> %23)
  %111 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %103, <64 x float> %106, <256 x i1> %23)
  %112 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %104, <64 x float> %106, <256 x i1> %24)
  %113 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %110, <64 x float> %80, <64 x float> %107, <256 x i1> %23)
  %114 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %111, <64 x float> %67, <64 x float> %105, <256 x i1> %23)
  %115 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %112, <64 x float> %70, <64 x float> %105, <256 x i1> %24)
  %116 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %113, <64 x float> %95, <64 x float> %108, <256 x i1> %23)
  %117 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %114, <64 x float> %83, <64 x float> %107, <256 x i1> %23)
  %118 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %115, <64 x float> %86, <64 x float> %107, <256 x i1> %24)
  %119 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %117, <64 x float> %98, <64 x float> %108, <256 x i1> %23)
  %120 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %118, <64 x float> %101, <64 x float> %108, <256 x i1> %24)
  %121 = mul i64 %77, 4
  %122 = getelementptr i8, ptr addrspace(6) %0, i64 %121
  %123 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %122, i32 0, i32 3, i32 0)
  %124 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %123, <256 x i1> %23, i32 1)
  %125 = mul i64 %90, 4
  %126 = getelementptr i8, ptr addrspace(6) %4, i64 %125
  %127 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %126, i32 0, i32 0, i32 0)
  %128 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %116, <64 x float> %127, <64 x float> %124, <256 x i1> %23)
  %129 = mul i64 %91, 4
  %130 = getelementptr i8, ptr addrspace(6) %4, i64 %129
  %131 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %130, i32 0, i32 0, i32 0)
  %132 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %119, <64 x float> %131, <64 x float> %124, <256 x i1> %23)
  %133 = mul i64 %92, 4
  %134 = getelementptr i8, ptr addrspace(6) %4, i64 %133
  %135 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %134, i32 0, i32 0, i32 0)
  %136 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %120, <64 x float> %135, <64 x float> %124, <256 x i1> %24)
  call void @llvm.hivm.mem.bar.vld.vst()
  %137 = mul i64 %51, 4
  %138 = getelementptr i8, ptr addrspace(6) %4, i64 %137
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %128, ptr addrspace(6) %138, i32 0, i32 2, i32 0, <256 x i1> %23)
  call void @llvm.hivm.mem.bar.vst.vst()
  %139 = mul i64 %52, 4
  %140 = getelementptr i8, ptr addrspace(6) %4, i64 %139
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %132, ptr addrspace(6) %140, i32 0, i32 2, i32 0, <256 x i1> %23)
  call void @llvm.hivm.mem.bar.vst.vst()
  %141 = add i64 %37, 1
  %142 = mul i64 %53, 4
  %143 = getelementptr i8, ptr addrspace(6) %4, i64 %142
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %136, ptr addrspace(6) %143, i32 0, i32 2, i32 0, <256 x i1> %27)
  call void @llvm.hivm.mem.bar.vst.vld()
  %144 = add i64 %38, 1
  %145 = mul i64 %141, 4
  %146 = getelementptr i8, ptr addrspace(6) %5, i64 %145
  %147 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %146, i32 0, i32 3, i32 0)
  %148 = add i64 %38, 5
  %149 = mul i64 %144, 4
  %150 = getelementptr i8, ptr addrspace(6) %0, i64 %149
  %151 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %150, i32 0, i32 3, i32 0)
  %152 = add i64 %38, 9
  %153 = mul i64 %148, 4
  %154 = getelementptr i8, ptr addrspace(6) %0, i64 %153
  %155 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %154, i32 0, i32 3, i32 0)
  %156 = add i64 %38, 13
  %157 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %151, <256 x i1> %23, i32 1)
  %158 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %147, <256 x i1> %23, i32 1)
  %159 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %155, <256 x i1> %23, i32 1)
  %160 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %102, <64 x float> %158, <256 x i1> %23)
  %161 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %160, <64 x float> %64, <64 x float> %157, <256 x i1> %23)
  %162 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %161, <64 x float> %80, <64 x float> %159, <256 x i1> %23)
  %163 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %103, <64 x float> %158, <256 x i1> %23)
  %164 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %104, <64 x float> %158, <256 x i1> %24)
  %165 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %163, <64 x float> %67, <64 x float> %157, <256 x i1> %23)
  %166 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %164, <64 x float> %70, <64 x float> %157, <256 x i1> %24)
  %167 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %165, <64 x float> %83, <64 x float> %159, <256 x i1> %23)
  %168 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %166, <64 x float> %86, <64 x float> %159, <256 x i1> %24)
  %169 = mul i64 %152, 4
  %170 = getelementptr i8, ptr addrspace(6) %0, i64 %169
  %171 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %170, i32 0, i32 3, i32 0)
  %172 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %171, <256 x i1> %23, i32 1)
  %173 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %162, <64 x float> %95, <64 x float> %172, <256 x i1> %23)
  %174 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %167, <64 x float> %98, <64 x float> %172, <256 x i1> %23)
  %175 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %168, <64 x float> %101, <64 x float> %172, <256 x i1> %24)
  %176 = mul i64 %156, 4
  %177 = getelementptr i8, ptr addrspace(6) %0, i64 %176
  %178 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %177, i32 0, i32 3, i32 0)
  %179 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %178, <256 x i1> %23, i32 1)
  %180 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %173, <64 x float> %127, <64 x float> %179, <256 x i1> %23)
  %181 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %174, <64 x float> %131, <64 x float> %179, <256 x i1> %23)
  %182 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %175, <64 x float> %135, <64 x float> %179, <256 x i1> %24)
  %183 = mul i64 %58, 4
  %184 = getelementptr i8, ptr addrspace(6) %4, i64 %183
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %180, ptr addrspace(6) %184, i32 0, i32 2, i32 0, <256 x i1> %23)
  call void @llvm.hivm.mem.bar.vst.vst()
  %185 = mul i64 %59, 4
  %186 = getelementptr i8, ptr addrspace(6) %4, i64 %185
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %181, ptr addrspace(6) %186, i32 0, i32 2, i32 0, <256 x i1> %23)
  call void @llvm.hivm.mem.bar.vst.vst()
  %187 = mul i64 %60, 4
  %188 = getelementptr i8, ptr addrspace(6) %4, i64 %187
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %182, ptr addrspace(6) %188, i32 0, i32 2, i32 0, <256 x i1> %27)
  %189 = add i64 %37, 2
  call void @llvm.hivm.mem.bar.vst.vld()
  %190 = add i64 %38, 2
  %191 = mul i64 %189, 4
  %192 = getelementptr i8, ptr addrspace(6) %5, i64 %191
  %193 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %192, i32 0, i32 3, i32 0)
  %194 = add i64 %38, 6
  %195 = mul i64 %190, 4
  %196 = getelementptr i8, ptr addrspace(6) %0, i64 %195
  %197 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %196, i32 0, i32 3, i32 0)
  %198 = add i64 %38, 10
  %199 = mul i64 %194, 4
  %200 = getelementptr i8, ptr addrspace(6) %0, i64 %199
  %201 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %200, i32 0, i32 3, i32 0)
  %202 = add i64 %38, 14
  %203 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %197, <256 x i1> %23, i32 1)
  %204 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %193, <256 x i1> %23, i32 1)
  %205 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %201, <256 x i1> %23, i32 1)
  %206 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %102, <64 x float> %204, <256 x i1> %23)
  %207 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %206, <64 x float> %64, <64 x float> %203, <256 x i1> %23)
  %208 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %207, <64 x float> %80, <64 x float> %205, <256 x i1> %23)
  %209 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %103, <64 x float> %204, <256 x i1> %23)
  %210 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %104, <64 x float> %204, <256 x i1> %24)
  %211 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %209, <64 x float> %67, <64 x float> %203, <256 x i1> %23)
  %212 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %210, <64 x float> %70, <64 x float> %203, <256 x i1> %24)
  %213 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %211, <64 x float> %83, <64 x float> %205, <256 x i1> %23)
  %214 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %212, <64 x float> %86, <64 x float> %205, <256 x i1> %24)
  %215 = mul i64 %198, 4
  %216 = getelementptr i8, ptr addrspace(6) %0, i64 %215
  %217 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %216, i32 0, i32 3, i32 0)
  %218 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %217, <256 x i1> %23, i32 1)
  %219 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %208, <64 x float> %95, <64 x float> %218, <256 x i1> %23)
  %220 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %213, <64 x float> %98, <64 x float> %218, <256 x i1> %23)
  %221 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %214, <64 x float> %101, <64 x float> %218, <256 x i1> %24)
  %222 = mul i64 %202, 4
  %223 = getelementptr i8, ptr addrspace(6) %0, i64 %222
  %224 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %223, i32 0, i32 3, i32 0)
  %225 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %224, <256 x i1> %23, i32 1)
  %226 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %219, <64 x float> %127, <64 x float> %225, <256 x i1> %23)
  %227 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %220, <64 x float> %131, <64 x float> %225, <256 x i1> %23)
  %228 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %221, <64 x float> %135, <64 x float> %225, <256 x i1> %24)
  %229 = mul i64 %74, 4
  %230 = getelementptr i8, ptr addrspace(6) %4, i64 %229
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %226, ptr addrspace(6) %230, i32 0, i32 2, i32 0, <256 x i1> %23)
  call void @llvm.hivm.mem.bar.vst.vst()
  %231 = mul i64 %75, 4
  %232 = getelementptr i8, ptr addrspace(6) %4, i64 %231
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %227, ptr addrspace(6) %232, i32 0, i32 2, i32 0, <256 x i1> %23)
  call void @llvm.hivm.mem.bar.vst.vst()
  %233 = mul i64 %76, 4
  %234 = getelementptr i8, ptr addrspace(6) %4, i64 %233
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %228, ptr addrspace(6) %234, i32 0, i32 2, i32 0, <256 x i1> %27)
  %235 = add i64 %37, 3
  call void @llvm.hivm.mem.bar.vst.vld()
  %236 = add i64 %38, 3
  %237 = mul i64 %235, 4
  %238 = getelementptr i8, ptr addrspace(6) %5, i64 %237
  %239 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %238, i32 0, i32 3, i32 0)
  %240 = add i64 %38, 7
  %241 = mul i64 %236, 4
  %242 = getelementptr i8, ptr addrspace(6) %0, i64 %241
  %243 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %242, i32 0, i32 3, i32 0)
  %244 = add i64 %38, 11
  %245 = mul i64 %240, 4
  %246 = getelementptr i8, ptr addrspace(6) %0, i64 %245
  %247 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %246, i32 0, i32 3, i32 0)
  %248 = add i64 %38, 15
  %249 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %239, <256 x i1> %23, i32 1)
  %250 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %243, <256 x i1> %23, i32 1)
  %251 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %247, <256 x i1> %23, i32 1)
  %252 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %102, <64 x float> %249, <256 x i1> %23)
  %253 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %103, <64 x float> %249, <256 x i1> %23)
  %254 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %104, <64 x float> %249, <256 x i1> %24)
  %255 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %252, <64 x float> %64, <64 x float> %250, <256 x i1> %23)
  %256 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %253, <64 x float> %67, <64 x float> %250, <256 x i1> %23)
  %257 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %254, <64 x float> %70, <64 x float> %250, <256 x i1> %24)
  %258 = mul i64 %244, 4
  %259 = getelementptr i8, ptr addrspace(6) %0, i64 %258
  %260 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %259, i32 0, i32 3, i32 0)
  %261 = mul i64 %248, 4
  %262 = getelementptr i8, ptr addrspace(6) %0, i64 %261
  %263 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %262, i32 0, i32 3, i32 0)
  %264 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %255, <64 x float> %80, <64 x float> %251, <256 x i1> %23)
  %265 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %256, <64 x float> %83, <64 x float> %251, <256 x i1> %23)
  %266 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %257, <64 x float> %86, <64 x float> %251, <256 x i1> %24)
  %267 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %260, <256 x i1> %23, i32 1)
  %268 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %263, <256 x i1> %23, i32 1)
  %269 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %264, <64 x float> %95, <64 x float> %267, <256 x i1> %23)
  %270 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %265, <64 x float> %98, <64 x float> %267, <256 x i1> %23)
  %271 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %266, <64 x float> %101, <64 x float> %267, <256 x i1> %24)
  %272 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %269, <64 x float> %127, <64 x float> %268, <256 x i1> %23)
  %273 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %270, <64 x float> %131, <64 x float> %268, <256 x i1> %23)
  %274 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %271, <64 x float> %135, <64 x float> %268, <256 x i1> %24)
  %275 = mul i64 %90, 4
  %276 = getelementptr i8, ptr addrspace(6) %4, i64 %275
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %272, ptr addrspace(6) %276, i32 0, i32 2, i32 0, <256 x i1> %23)
  call void @llvm.hivm.mem.bar.vst.vst()
  %277 = mul i64 %91, 4
  %278 = getelementptr i8, ptr addrspace(6) %4, i64 %277
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %273, ptr addrspace(6) %278, i32 0, i32 2, i32 0, <256 x i1> %23)
  call void @llvm.hivm.mem.bar.vst.vst()
  %279 = mul i64 %92, 4
  %280 = getelementptr i8, ptr addrspace(6) %4, i64 %279
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %274, ptr addrspace(6) %280, i32 0, i32 2, i32 0, <256 x i1> %27)
  call void @llvm.hivm.mem.bar.vv.all()
  %281 = add i64 %30, 1
  br label %29

282:                                              ; preds = %29
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %282
  %283 = add i64 %7, 1
  br label %6, !llvm.loop !1

284:                                              ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
