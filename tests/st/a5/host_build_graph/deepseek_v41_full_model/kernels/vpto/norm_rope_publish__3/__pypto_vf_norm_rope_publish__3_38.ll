; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.mem.bar.vst.vld()

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float>, <64 x float>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float>, <64 x float>)

define void @__pypto_vf_norm_rope_publish__3_38(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 12992
  %4 = getelementptr float, ptr addrspace(6) %0, i64 15552
  %5 = getelementptr float, ptr addrspace(6) %0, i64 15808
  %6 = getelementptr float, ptr addrspace(6) %0, i64 2048
  %7 = getelementptr bfloat, ptr addrspace(6) %0, i64 25472
  br label %8

8:                                                ; preds = %aivscope.latch, %2
  %9 = phi i64 [ %81, %aivscope.latch ], [ 0, %2 ]
  %10 = icmp slt i64 %9, 1
  br i1 %10, label %11, label %82

11:                                               ; preds = %8
  %12 = getelementptr bfloat, ptr addrspace(6) %7, i64 0
  %13 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %14 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %15 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %16

16:                                               ; preds = %53, %11
  %17 = phi i64 [ %79, %53 ], [ 0, %11 ]
  %18 = icmp slt i64 %17, %1
  br i1 %18, label %19, label %80

19:                                               ; preds = %16
  %20 = mul i64 %17, 64
  %21 = mul i64 %17, 32
  %22 = mul i64 %20, 4
  %23 = getelementptr i8, ptr addrspace(6) %3, i64 %22
  %24 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %23, i32 0, i32 0, i32 0)
  %25 = mul i64 %21, 4
  %26 = getelementptr i8, ptr addrspace(6) %4, i64 %25
  %27 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %26, i32 0, i32 0, i32 0)
  %28 = mul i64 %21, 4
  %29 = getelementptr i8, ptr addrspace(6) %5, i64 %28
  %30 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %29, i32 0, i32 0, i32 0)
  call void @llvm.hivm.mem.bar.vld.vst()
  %31 = mul i64 %17, 512
  br label %32

32:                                               ; preds = %36, %19
  %33 = phi i16 [ %52, %36 ], [ 0, %19 ]
  %34 = phi ptr addrspace(6) [ %45, %36 ], [ %12, %19 ]
  %35 = icmp slt i16 %33, 7
  br i1 %35, label %36, label %53

36:                                               ; preds = %32
  %37 = sext i16 %33 to i64
  %38 = mul i64 %37, 64
  %39 = add i64 %31, %38
  %40 = mul i64 %39, 4
  %41 = getelementptr i8, ptr addrspace(6) %6, i64 %40
  %42 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %41, i32 0, i32 0, i32 0)
  %43 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %34, i32 128, i32 14, i32 1)
  %44 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %43, 0
  %45 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %43, 1
  %46 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %44, <256 x i1> %15, i32 0)
  %47 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %42, <64 x float> %24, <256 x i1> %13)
  %48 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %47, <64 x float> %46, <256 x i1> %13)
  %49 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %48, <256 x i1> %13, i32 0, i32 0, i32 0)
  %50 = mul i64 %39, 2
  %51 = getelementptr i8, ptr addrspace(6) %0, i64 %50
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %49, ptr addrspace(6) %51, i32 0, i32 7, i32 0, <256 x i1> %13)
  call void @llvm.hivm.mem.bar.vv.all()
  %52 = add i16 %33, 1
  br label %32

53:                                               ; preds = %32
  %54 = add i64 %31, 448
  call void @llvm.hivm.mem.bar.vst.vld()
  %55 = mul i64 %54, 4
  %56 = getelementptr i8, ptr addrspace(6) %6, i64 %55
  %57 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %56, i32 0, i32 0, i32 0)
  %58 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %7, i32 896, i32 14, i32 0)
  %59 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %58, <256 x i1> %15, i32 0)
  %60 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %24, <256 x i1> %13)
  %61 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %60, <64 x float> %59, <256 x i1> %13)
  %62 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %61, <256 x i1> %13, i32 0, i32 0, i32 0)
  %63 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %62, <256 x i1> %15, i32 0)
  %64 = call { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float> %63, <64 x float> %63)
  %65 = extractvalue { <64 x float>, <64 x float> } %64, 0
  %66 = extractvalue { <64 x float>, <64 x float> } %64, 1
  %67 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %65, <64 x float> %27, <256 x i1> %14)
  %68 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %65, <64 x float> %30, <256 x i1> %14)
  %69 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %66, <64 x float> %30, <256 x i1> %14)
  %70 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %66, <64 x float> %27, <256 x i1> %14)
  %71 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %67, <64 x float> %69, <256 x i1> %14)
  %72 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %68, <64 x float> %70, <256 x i1> %14)
  %73 = call { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float> %71, <64 x float> %72)
  %74 = extractvalue { <64 x float>, <64 x float> } %73, 0
  %75 = extractvalue { <64 x float>, <64 x float> } %73, 1
  %76 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %74, <256 x i1> %13, i32 0, i32 0, i32 0)
  %77 = mul i64 %54, 2
  %78 = getelementptr i8, ptr addrspace(6) %0, i64 %77
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %76, ptr addrspace(6) %78, i32 0, i32 7, i32 0, <256 x i1> %13)
  call void @llvm.hivm.mem.bar.vv.all()
  %79 = add i64 %17, 1
  br label %16

80:                                               ; preds = %16
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %80
  %81 = add i64 %9, 1
  br label %8, !llvm.loop !1

82:                                               ; preds = %8
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
